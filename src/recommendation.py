from __future__ import annotations

import math
import os
import re
import statistics
from dataclasses import dataclass
from typing import Any

from menu_semantics import (
    annotate_item,
    is_alcohol,
    role_of,
    spice_confirmation_note,
    spice_exceeds_limit,
    strict_spice_limit,
)
from menu_vocabulary import narrow_like_terms
from observability import emit
from table_menu import compose_table, describe_unmet, diagnose_table, is_shared_table

UNKNOWN_PRICE = float("inf")


@dataclass(frozen=True)
class RecommendationPolicy:
    service_rate: float = 0.10
    people_per_main: int = 2
    people_per_side: int = 4
    people_per_drink: int = 4
    people_per_dessert: int = 6
    default_need_drink: bool = True


def _price(value: Any) -> float | None:
    """price == 0 是專案的時價慣例（main.normalize_menu 會補「時價」標籤），
    當成 0 元會讓時價品項免費入選、還永遠在預算內。一律視為價格未知。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if number > 0 else None
    match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
    if not match:
        return None
    number = float(match.group())
    return number if number > 0 else None


def _flatten_menu(menu: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    restaurants = menu.get("restaurants")
    if isinstance(restaurants, dict):
        for restaurant_name, restaurant in restaurants.items():
            categories = restaurant.get("categories", {}) if isinstance(restaurant, dict) else {}
            if not isinstance(categories, dict):
                continue
            for category_name, category in categories.items():
                items = category.get("items", []) if isinstance(category, dict) else []
                for item in items:
                    if isinstance(item, dict) and str(item.get("name") or "").strip():
                        rows.append(
                            {
                                **item,
                                "name": str(item.get("name")).strip(),
                                "price": _price(item.get("price")),
                                "category": str(category_name),
                                "restaurant": str(restaurant_name),
                            }
                        )
        return rows

    categories = menu.get("categories")
    if isinstance(categories, list):
        for category in categories:
            if not isinstance(category, dict):
                continue
            for item in category.get("items", []):
                if isinstance(item, dict) and str(item.get("name") or "").strip():
                    rows.append(
                        {
                            **item,
                            "name": str(item.get("name")).strip(),
                            "price": _price(item.get("price")),
                            "category": str(category.get("name") or "未分類"),
                        }
                    )
    return rows


_VARIANT_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # 順序有意義：先判湯，否則「當歸鴨肉湯」會因為帶「肉」被歸到別類。
    ("湯", ("湯", "羹")),
    ("飯", ("飯", "丼", "粥")),
    ("麵", ("麵", "麵線", "冬粉", "米粉", "粄條", "noodle", "pasta")),
    ("點心", ("餅", "包", "餃", "捲", "酥")),
    ("盤", ("盤", "拼盤")),
)


def _variant_key(name: str) -> str:
    """粗略的品項型態，只用來判斷「這兩樣是不是同一種東西」。"""
    value = str(name).casefold()
    for key, words in _VARIANT_WORDS:
        if any(word in value for word in words):
            return key
    return "其他"


def _interleave_variants(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """讓同一組推薦不要擠在同一種品項上（例如三碗都是麵）。

    價格相同時 sort_key 只能拿菜名的字碼位當最後順序，那等於隨機——實測會
    出現「乾麵 40 / 香拌麵線 40 都入選，同價的鴨肉飯(小) 40 永遠差一名」。
    這裡照原順序把品項分進型態桶再輪流取，桶內順序不動，所以偏好分數與價格
    的優先權都還在，只是不同型態會被提前。
    """
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(_variant_key(row["name"]), []).append(row)
    if len(buckets) < 2:
        return rows
    order = list(buckets.values())
    merged: list[dict[str, Any]] = []
    while any(order):
        for bucket in order:
            if bucket:
                merged.append(bucket.pop(0))
    return merged


def _preferred(item: dict[str, Any], preferred_dish: str | None) -> bool:
    if not preferred_dish:
        return False
    name = str(item["name"]).casefold()
    aliases = {
        "漢堡": ("堡", "burger"),
        "吐司": ("吐司", "toast"),
        "貝果": ("貝果", "bagel"),
        "套餐": ("套餐", "combo"),
    }
    words = aliases.get(str(preferred_dish), (str(preferred_dish).casefold(),))
    return any(word in name for word in words)


def _target_count(people: int, divisor: int) -> int:
    return max(1, math.ceil(people / divisor))


def _service_unknown(prefs: dict[str, Any]) -> bool:
    return "serviceRate" in prefs and prefs["serviceRate"] is None


def _meta(
    prefs: dict[str, Any],
    budget: float | None,
    people: int,
    need_drink: bool,
    service_rate: float,
    subtotal: float = 0.0,
) -> dict[str, Any]:
    return {
        "budget": budget,
        "people": people,
        "needDrink": need_drink,
        "spiceLevel": prefs.get("spiceLevel"),
        "spiceMaximum": strict_spice_limit(prefs),
        "cuisine": prefs.get("cuisine"),
        # 呼叫端明確傳 serviceRate=None 表示菜單沒標服務費：不估算，回傳 None
        "serviceRate": None if _service_unknown(prefs) else service_rate,
        "estimatedSubtotal": round(subtotal, 2),
        "estimatedTotal": round(subtotal * (1 + service_rate), 2),
    }


def _table_role(item: dict[str, Any]) -> str:
    """與 _recommend_impl 分組相同的角色判斷（不含依價格改判的加點）。"""
    raw_semantic = item.get("semantic")
    role = str((raw_semantic or {}).get("role") or "") if isinstance(raw_semantic, dict) else ""
    if role in {"main", "side", "drink", "dessert", "other"}:
        return role
    return role_of(str(item.get("name") or ""), str(item.get("category") or ""))


def _recommend_impl(
    menu: dict[str, Any],
    prefs: dict[str, Any] | None = None,
    top_k: int = 5,
    model: str | None = None,
    *,
    policy: RecommendationPolicy | None = None,
    semantic_enabled: bool = True,
) -> dict[str, Any]:
    """Return a deterministic, budget-safe meal plan.

    `top_k` is a hard contract. `budget` includes the configured service rate,
    and `people` changes the requested number of mains/sides/drinks.
    """
    del model  # Kept in the public signature for backward compatibility.
    prefs = dict(prefs or {})
    policy = policy or RecommendationPolicy()
    limit = max(0, int(top_k))

    raw_budget = prefs.get("budget")
    try:
        budget = float(raw_budget) if raw_budget is not None else None
    except (TypeError, ValueError):
        budget = None
    if budget is not None and budget < 0:
        budget = None

    try:
        people = max(1, min(50, int(prefs.get("people") or 1)))
    except (TypeError, ValueError):
        people = 1
    need_drink = bool(prefs.get("needDrink", policy.default_need_drink))
    # 沒指定時沿用政策預設（評測與既有呼叫不變）；明確給 None 代表菜單沒標服務費，
    # 不能自己假設 10%——以前一般問法會說「加服務費約 1386 元」，按鈕選餐卻說
    # 「服務費未提供」（2026-11-29 展示實測）。
    raw_rate = prefs.get("serviceRate", policy.service_rate)
    service_rate = 0.0 if raw_rate is None else max(0.0, min(1.0, float(raw_rate)))
    if budget is not None and prefs.get("budgetBasis") == "per_person":
        budget *= people

    flattened = _flatten_menu(menu)
    all_items = (
        [annotate_item(item, str(item.get("category") or "")) for item in flattened]
        if semantic_enabled
        else flattened
    )
    if not all_items:
        return {
            "items": [],
            "notes": "菜單中沒有找到任何菜品",
            "meta": _meta(prefs, budget, people, need_drink, service_rate),
        }
    if limit == 0:
        return {
            "items": [],
            "notes": "top_k 為 0，未產生推薦",
            "meta": _meta(prefs, budget, people, need_drink, service_rate),
        }

    excludes = [str(value).casefold() for value in prefs.get("excludes", []) if str(value).strip()]
    raw_spice_profile = prefs.get("spiceProfile")
    spice_profile: dict[str, Any] = (
        dict(raw_spice_profile) if semantic_enabled and isinstance(raw_spice_profile, dict) else {}
    )
    spice_limit = strict_spice_limit(prefs)
    allergies = (
        {str(value) for value in prefs.get("allergens", []) if str(value).strip()}
        if semantic_enabled
        else set()
    )
    dietary = (
        {str(value) for value in prefs.get("dietaryRestrictions", []) if str(value).strip()}
        if semantic_enabled
        else set()
    )
    require_known_price = bool(prefs.get("requireKnownPrice"))
    candidates = []
    for item in all_items:
        if any(word in str(item["name"]).casefold() for word in excludes):
            continue
        # 「只選明確標價的」：沒有預算時，時價／未標價的品項也不推薦
        if require_known_price and item.get("price") is None:
            continue
        raw_semantic = item.get("semantic")
        semantic: dict[str, Any] = dict(raw_semantic) if isinstance(raw_semantic, dict) else {}
        raw_allergens = semantic.get("allergens")
        allergen_data: dict[str, Any] = (
            dict(raw_allergens) if isinstance(raw_allergens, dict) else {}
        )
        item_allergens = {str(value) for value in allergen_data.get("values", [])}
        flags = {str(value) for value in semantic.get("dietaryFlags", [])}
        conflicts = {str(value) for value in semantic.get("dietaryConflicts", [])}
        # 舊版是「不確定就排除」，而 deterministic 標註的 known 永遠是 False、
        # dietaryFlags 永遠是空的——結果只要使用者提到過敏或吃素，候選就會被
        # 清成零項。現在只排除確定衝突的，不確定的保留但標記，由排序壓到後面
        # 並在 notes 提醒使用者向店家確認。
        if (allergies & item_allergens) or (dietary & conflicts):
            continue
        uncertain = bool(allergies and not allergen_data.get("known")) or bool(
            dietary and not dietary.issubset(flags)
        )
        raw_spice = semantic.get("spice")
        if spice_limit is not None and not semantic_enabled:
            # The legacy/shadow ranking still needs to enforce explicit menu restrictions.
            raw_spice = annotate_item(item, item["category"])["semantic"].get("spice")
        spice_data: dict[str, Any] = dict(raw_spice) if isinstance(raw_spice, dict) else {}
        if spice_exceeds_limit(spice_data, spice_limit):
            continue
        spice_note = spice_confirmation_note(spice_data, spice_limit)
        candidates.append({
            **item,
            "dietUncertain": uncertain,
            "spiceUncertain": bool(spice_note),
            "spiceNote": spice_note,
        })
    if not candidates:
        return {
            "items": [],
            "notes": "根據您的條件，沒有找到合適的菜品",
            "meta": _meta(prefs, budget, people, need_drink, service_rate),
        }

    priced = [item["price"] for item in candidates if item["price"] is not None]
    addon_names = set()
    if len(priced) >= 3:
        median_price = statistics.median(priced)
        addon_names = {
            item["name"]
            for item in candidates
            # 便宜的「加飯」仍要改判配菜（見 test_addon_below_40_percent...），
            # 但飲料和甜點不該因為便宜就變配菜：熱炒店的中位數很高，照價格一刀切
            # 會讓 $40 的汽水、$80 的冰淇淋都變成配菜，飲料那一欄就只剩啤酒可選。
            if item["price"] is not None and median_price > 0
            and item["price"] < median_price * 0.4
            and str((item.get("semantic") or {}).get("role") or "") not in {"drink", "dessert"}
        }

    groups: dict[str, list[dict[str, Any]]] = {
        "main": [],
        "side": [],
        "drink": [],
        "dessert": [],
        "other": [],
    }
    preferred_dish = prefs.get("preferredDish")
    liked_terms = [str(value).casefold() for value in prefs.get("likes", [])]
    # 整詞比不到時的退路：「鵝肉」在鵝肉店一道都對不到（菜名是鵝油／鵝頭／鵝鍋）。
    liked_narrow = [
        word.casefold()
        for value in prefs.get("likes", [])
        for word in narrow_like_terms(str(value))
    ]
    spice_target = spice_profile.get("target")
    for item in candidates:
        raw_semantic = item.get("semantic")
        semantic = dict(raw_semantic) if isinstance(raw_semantic, dict) else {}
        semantic_role = str(semantic.get("role") or "")
        kind = (
            "side"
            if item["name"] in addon_names
            else (semantic_role if semantic_role in groups
                  else role_of(item["name"], str(item.get("category") or "")))
        )
        preferred = _preferred(item, preferred_dish)
        score = 1.0 if preferred else 0.0
        name_cf = str(item["name"]).casefold()
        if any(term in name_cf for term in liked_terms):
            score += 0.8
        elif any(term in name_cf for term in liked_narrow):
            # 食材字命中比整詞命中弱：整詞說得更明確，不該被退路蓋過去。
            score += 0.4
        raw_spice = semantic.get("spice")
        spice_data = dict(raw_spice) if isinstance(raw_spice, dict) else {}
        item_spice = spice_data.get("max")
        if spice_target is not None:
            score += (
                -0.35
                if item_spice is None
                else max(0.0, 1.0 - abs(int(item_spice) - int(spice_target)) / 5)
            )
        item = {
            **item,
            "kind": kind,
            "preferred": preferred,
            "preferenceScore": score,
            "alcohol": is_alcohol(str(item["name"]), str(item.get("category") or "")),
        }
        groups[kind].append(item)

    wants_alcohol = any(
        is_alcohol(str(term))
        for term in (*prefs.get("likes", []), prefs.get("preferredDish") or "")
    )

    def sort_key(item: dict[str, Any]):
        return (
            # 成分確定的一律排在不確定的前面——安全性優先於偏好分數。
            bool(item.get("dietUncertain")),
            # 沒點名要酒就把酒排到最後：預設要配飲料時不該自動配一杯酒。
            bool(item.get("alcohol")) and not wants_alcohol,
            -float(item.get("preferenceScore") or 0),
            item["price"] is None,
            item["price"] if item["price"] is not None else UNKNOWN_PRICE,
            item["name"],
        )

    def certainty_rank(item: dict[str, Any]) -> tuple[bool, bool]:
        return item["dietUncertain"], item["spiceUncertain"]

    for kind in list(groups):
        groups[kind].sort(key=sort_key)
        groups[kind] = _interleave_variants(groups[kind])
        if spice_limit is not None:
            groups[kind].sort(key=certainty_rank)

    food_budget = budget / (1 + service_rate) if budget is not None else None
    selected: list[dict[str, Any]] = []
    subtotal = 0.0

    def add_item(item: dict[str, Any], kind: str, reason: str) -> None:
        nonlocal subtotal
        if item["spiceNote"]:
            reason += "。" + item["spiceNote"]
        selected.append({
            "name": item["name"],
            "price": item["price"],
            "category": item["category"],
            "reason": reason,
            "type": kind,
            "uncertain": item["dietUncertain"],
        })
        subtotal += item["price"] or 0.0

    def take(kind: str, count: int, reason: str, generous: bool = False) -> None:
        rows = groups[kind]
        if generous:
            # 由便宜往貴取，三個人六百塊的預算只會點到兩百出頭，AI 每次都得說
            # 「離預算還很遠」。補位這一段改成先挑吃得實在的，仍受 food_budget
            # 卡關，所以預算緊的時候會自然退回便宜品項。
            rows = sorted(rows, key=lambda item: -(item["price"] or 0))
            if spice_limit is not None:
                rows.sort(key=certainty_rank)
        for item in rows:
            if count <= 0 or len(selected) >= limit:
                break
            price = item["price"]
            if food_budget is not None and (price is None or subtotal + price > food_budget + 1e-9):
                continue
            add_item(item, kind, reason)
            count -= 1

    # 合菜／熱炒／燒肉店：一桌人點一桌菜，不是一人一道主餐。照單點的規則走會
    # 推出一桌火鍋加壽司、沒有青菜也沒有主食，預算還用不到兩成。
    # 用整份菜單判斷店型，不能用篩選後的候選：同一家店在推薦與選餐兩邊必須
    # 得到一樣的答案，否則「不吃牛」之類的條件會把一家店變成另一種店。
    if is_shared_table(
        len(all_items),
        sum(
            1
            for item in all_items
            if str((item.get("semantic") or {}).get("role") or "") == "main"
        ),
    ):
        # 飲料的錢要先留下來。compose_table 拿到整個 food_budget 就會把它花在
        # 菜上（「兩個人 預算1000 要飲料」湊到 $880，只剩 $29），接著下面的
        # take("drink") 因為加上去會超支，一杯都點不到——使用者明明說了要飲料。
        # 留的金額就是 take() 接下來會挑的那幾杯，上限壓在食物預算的四分之一，
        # 免得一桌菜為了留飲料錢變寒酸。
        drink_count = _target_count(people, policy.people_per_drink) if need_drink else 0
        drink_reserve = 0.0
        if drink_count and food_budget is not None:
            priced = [row for row in groups["drink"] if row.get("price") is not None]
            drink_reserve = min(
                sum(row["price"] for row in priced[:drink_count]),
                food_budget * 0.25,
            )
        table_pool = [*groups["main"], *groups["side"], *groups["other"]]
        # 診斷要拿「套用使用者條件之前」的同一批菜比對。以前直接看 table_pool，
        # 使用者說「不吃鍋」也會被講成「這家店的菜單上沒有湯鍋」。
        menu_table_rows = [
            item for item in all_items
            if _table_role(item) not in {"drink", "dessert"}
        ]
        table_budget = None if food_budget is None else food_budget - drink_reserve
        table = compose_table(table_pool, people, table_budget)
        unmet = diagnose_table(menu_table_rows, table_pool, table, people, table_budget)
        absent = [entry["constraint"] for entry in unmet if entry["constraint"] != "道數"]
        for row in table:
            add_item(row, row["bucket"], f"一桌菜的{row['bucket']}")
        if drink_count:
            # top_k 是「一桌幾道菜」的上限，不該連飲料的位子也一起吃掉：六個人
            # 的一桌正好湊滿 top_k 時，take() 的 len(selected) >= limit 會立刻
            # 跳出，就算預算還有剩也點不到飲料。下面的回傳本來就允許超過 limit。
            limit = max(limit, len(selected) + drink_count)
            take("drink", drink_count, "搭配飲品")
        if not table:
            notes = "預算不足或沒有符合條件且價格明確的品項"
        else:
            notes = describe_unmet(unmet)
        return {
            "items": selected[: max(limit, len(selected))],
            "notes": notes,
            # 被跳過的必備類。評測與前端都需要分辨「規則挑得不好」與
            # 「菜單上就沒有這類菜」，不能只看最後那一桌少了什麼。
            "relaxedBuckets": absent,
            # 每一項未達成的條件與原因（absent_in_menu / excluded_by_user /
            # price_unknown / over_budget / search_not_found），與互動選餐共用。
            "unmet": unmet,
            "meta": _meta(prefs, budget, people, need_drink, service_rate, subtotal),
        }

    take("main", _target_count(people, policy.people_per_main), "主餐推薦")
    take("side", _target_count(people, policy.people_per_side), "搭配配菜")
    if need_drink:
        take("drink", _target_count(people, policy.people_per_drink), "搭配飲品")
    take("dessert", _target_count(people, policy.people_per_dessert), "搭配甜點")
    take("other", limit - len(selected), "額外推薦", generous=food_budget is not None)

    notes = ""
    if not selected:
        notes = "預算不足或沒有符合條件且價格明確的品項"
    elif allergies or dietary:
        unverified = [row["name"] for row in selected[:limit] if row.get("uncertain")]
        if unverified:
            notes = (
                "菜單只有品名沒有成分表，以下品項無法確認成分："
                + "、".join(unverified)
                + "。點餐時請再向店家確認。"
            )
    return {
        "items": selected[:limit],
        "notes": notes,
        # 單點路徑沒有「必備類別」的概念，永遠是空的。放在這裡只是讓兩條
        # 路徑的回傳形狀一致，呼叫端不必分情況處理。
        "relaxedBuckets": [],
        "unmet": [],
        "meta": _meta(prefs, budget, people, need_drink, service_rate, subtotal),
    }


def recommend(
    menu: dict[str, Any],
    prefs: dict[str, Any] | None = None,
    top_k: int = 5,
    model: str | None = None,
    *,
    policy: RecommendationPolicy | None = None,
) -> dict[str, Any]:
    enabled = os.getenv("SEMANTIC_RECOMMENDER_ENABLED", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    shadow = os.getenv("SEMANTIC_SHADOW_MODE", "false").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    semantic = _recommend_impl(
        menu,
        prefs,
        top_k,
        model,
        policy=policy,
        semantic_enabled=enabled or shadow,
    )
    if not shadow:
        return semantic
    legacy = _recommend_impl(
        menu,
        prefs,
        top_k,
        model,
        policy=policy,
        semantic_enabled=False,
    )
    emit(
        "recommendation.shadow_comparison",
        semanticItems=[item.get("name") for item in semantic.get("items", [])],
        legacyItems=[item.get("name") for item in legacy.get("items", [])],
        semanticEmpty=not bool(semantic.get("items")),
        legacyEmpty=not bool(legacy.get("items")),
    )
    return legacy
