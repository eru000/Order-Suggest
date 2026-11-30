import json
import io
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import menu_vision  # noqa: E402


def _without_price_info(items):
    """品項現在多帶 priceInfo（menu_price 契約 C1）；比對既有欄位時先拿掉。"""
    return [{key: value for key, value in item.items() if key != "priceInfo"} for item in items]


class MenuVisionTests(unittest.TestCase):
    def test_normalizes_categories_prices_and_duplicates(self):
        result = menu_vision.normalize_vision_result(
            {
                "restaurant_name": "照片店名",
                "source_type": "menu",
                "confidence": 1.4,
                "categories": [
                    {"name": "主餐", "items": [
                        {"name": "牛肉麵", "price": "NT$ 180"},
                        {"name": "牛肉麵", "price": 999},
                        {"name": "滷肉飯", "price": "時價"},
                    ]},
                ],
            },
            "使用者店名",
        )
        self.assertEqual(result["restaurant_name"], "使用者店名")
        self.assertEqual(result["confidence"], 1.0)
        self.assertEqual(_without_price_info(result["categories"][0]["items"]), [
            {"name": "牛肉麵", "price": 180.0},
            {"name": "滷肉飯", "price": None},
        ])
        self.assertEqual(result["categories"][0]["items"][1]["priceInfo"]["status"], "market")
        # 第二筆「牛肉麵 999」仍只保留第一筆，但不再靜默丟掉：記成待確認的價格衝突
        self.assertEqual(result["conflicts"], [{
            "type": "price", "source": "duplicate_name", "candidates": ["牛肉麵"],
            "prices": ["180", "999"], "resolved": False,
        }])

    def test_ambiguous_prices_are_not_guessed_into_unit_prices(self):
        """舊規則抓第一段數字：「1?0」變 1 元、「100～190」變 100 元。

        這類「看似合法的錯價」會直接進入預算判斷（委員5-3）。現在只有明確單價才給
        數字，其餘保留狀態與原文。
        """
        result = menu_vision.normalize_vision_result({"categories": [{"title": "主餐", "items": [
            {"dish": "燒鵝飯", "price": "1?0"},
            {"dish": "海鮮鍋", "price": "100～190"},
            {"dish": "鮮魚湯", "price": "約150"},
        ]}]})
        items = result["categories"][0]["items"]
        self.assertEqual([item["price"] for item in items], [None, None, None])
        self.assertEqual(
            [item["priceInfo"]["status"] for item in items], ["unreadable", "range", "range"]
        )
        self.assertEqual(items[0]["priceInfo"]["raw"], "1?0")

    def test_labelled_multi_price_is_split_into_variants(self):
        result = menu_vision.normalize_vision_result({"categories": [{"title": "麵", "items": [
            {"dish": "乾麵", "price": "大60/小45"},
            {"dish": "湯麵", "price": "60/45"},
        ]}]})
        got = [(item["name"], item["price"], item["priceInfo"]["status"])
               for item in result["categories"][0]["items"]]
        self.assertEqual(got, [
            ("乾麵（大）", 60.0, "fixed"),
            ("乾麵（小）", 45.0, "fixed"),
            ("湯麵", None, "multi"),  # 沒有標籤不知道哪個是大份，交給人工
        ])

    def test_same_name_different_price_is_flagged_not_silently_dropped(self):
        """實測舊版：「乾麵 45」「乾麵 55」只剩 45，沒有 warning，也沒有衝突。"""
        result = menu_vision.normalize_vision_result({"categories": [{"title": "麵", "items": [
            {"dish": "乾麵", "price": 45},
            {"dish": "乾麵", "price": 55},
            {"dish": "乾麵", "price": 45},
        ]}]})
        self.assertEqual(_without_price_info(result["categories"][0]["items"]), [{"name": "乾麵", "price": 45.0}])
        self.assertEqual(len(result["conflicts"]), 1)
        self.assertEqual(result["conflicts"][0]["prices"], ["45", "55"])

    def test_analyze_passes_duplicate_price_conflicts_to_review(self):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buffer, "PNG")

        def fake_vision(prompt, **kwargs):
            return json.dumps({"categories": [{"title": "麵", "items": [
                {"dish": "乾麵", "price": 45}, {"dish": "乾麵", "price": 55},
            ]}]}, ensure_ascii=False)

        result = menu_vision.analyze_menu_image(buffer.getvalue(), "image/png", vision_func=fake_vision)
        self.assertEqual(result["quality"]["conflictCount"], 1)
        self.assertEqual(result["conflicts"][0]["source"], "duplicate_name")

    def test_manual_price_correction_marks_price_info_as_human(self):
        result = menu_vision.normalize_vision_result(
            {"categories": [{"title": "主餐", "items": [{"dish": "燒鵝飯", "price": "1?0"}]}]}
        )
        corrected = menu_vision.apply_manual_correction(result, "改 1 價格 150")["result"]
        info = corrected["categories"][0]["items"][0]["priceInfo"]
        self.assertEqual((info["status"], info["value"], info["reason"]), ("fixed", 150.0, "人工修正"))

    def test_price_text_prompt_is_opt_in(self):
        """3.3：要求模型照抄價格原文、看不清的位數用 ?。改變模型行為，預設關閉。"""
        with mock.patch.dict(os.environ, {"VISION_PRICE_TEXT": ""}):
            default_prompt = menu_vision._tile_prompt("full", [0, 0, 10, 10], {})
        with mock.patch.dict(os.environ, {"VISION_PRICE_TEXT": "1"}):
            price_text_prompt = menu_vision._tile_prompt("full", [0, 0, 10, 10], {})
        self.assertIn("看不清價格用 null", default_prompt)
        self.assertIn('"price": 230', default_prompt)
        self.assertIn("1?0", price_text_prompt)
        self.assertIn('"price": "230"', price_text_prompt)

    def test_review_counts_flag_ambiguous_prices_and_open_conflicts(self):
        result = menu_vision.normalize_vision_result({"categories": [{"title": "主餐", "items": [
            {"dish": "燒鵝飯", "price": "1?0"},
            {"dish": "海鮮鍋", "price": "100～190"},
            {"dish": "湯麵", "price": "60/45"},
            {"dish": "滷肉飯", "price": None},
            {"dish": "雞腿飯", "price": "時價"},
            {"dish": "乾麵", "price": 45},
            {"dish": "乾麵", "price": 55},
        ]}]})
        self.assertEqual(menu_vision.review_counts(result), {"needsReviewCount": 4, "ambiguousPriceCount": 3, "priceOutlierCount": 0})
        result["conflicts"][0]["resolved"] = True
        self.assertEqual(menu_vision.review_counts(result)["needsReviewCount"], 3)

    def test_model_output_is_kept_when_human_corrects(self):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buffer, "PNG")

        def fake_vision(prompt, **kwargs):
            return json.dumps({"categories": [{"title": "主餐", "items": [
                {"dish": "燒鵝飯", "price": "1?0"}, {"dish": "叉燒飯", "price": 90},
            ]}]}, ensure_ascii=False)

        result = menu_vision.analyze_menu_image(buffer.getvalue(), "image/png", vision_func=fake_vision)
        self.assertEqual(result["quality"]["needsReviewCount"], 1)
        corrected = menu_vision.apply_manual_correction(result, "改 1 價格 150")["result"]
        self.assertEqual(corrected["categories"][0]["items"][0]["price"], 150)
        self.assertIsNone(corrected["modelCategories"][0]["items"][0]["price"])
        self.assertEqual(corrected["quality"]["needsReviewCount"], 0)
        persisted = menu_vision.to_persisted_document(corrected)
        self.assertIn("modelCategories", persisted)

    def test_single_character_item_survives_when_it_has_a_price(self):
        """加料吊牌常常只有一個字。

        不倒翁的木板就是「麵 20」「蛋 20」「叉燒 30」。舊的 len(name) < 2 會把
        前兩項無聲丟掉，而且不留 warning——eval 上看起來像模型沒讀到，實際上
        是解析這一關吃掉的。一個字又沒價格的（「元」「份」）仍然當雜訊擋掉。
        """
        result = menu_vision.normalize_vision_result({"categories": [{"title": "加料", "items": [
            {"dish": "麵", "price": 20},
            {"dish": "蛋", "price": 20},
            {"dish": "叉燒", "price": 30},
            {"dish": "元", "price": None},
        ]}]})
        got = [(item["name"], item["price"]) for cat in result["categories"] for item in cat["items"]]
        self.assertEqual([("麵", 20.0), ("蛋", 20.0), ("叉燒", 30.0)], got)

    def test_accepts_nested_array_shape_from_model(self):
        """模型無視 schema 回巢狀陣列時不能整批丟掉。

        實測 llama4scout 讀雙欄菜單時，右欄兩個切塊都回這個格式。舊版在
        `isinstance(raw_category, dict)` 就 continue 掉，導致 24 項的菜單
        只剩 14 項，而且 warnings 完全沒有提示。
        """
        result = menu_vision.normalize_vision_result(
            {"categories": [["麵類", [["乾麵", 45], ["大乾麵", "NT$55"], ["時價麵", None]]]]}
        )
        self.assertEqual(result["categories"][0]["name"], "麵類")
        self.assertEqual(_without_price_info(result["categories"][0]["items"]), [
            {"name": "乾麵", "price": 45.0},
            {"name": "大乾麵", "price": 55.0},
            {"name": "時價麵", "price": None},
        ])

    def test_analyze_encodes_image_and_parses_fenced_json(self):
        captured = {}

        def fake_vision(prompt, image_url, timeout):
            captured.update(prompt=prompt, image_url=image_url, timeout=timeout)
            return "```json\n" + json.dumps({
                "restaurant_name": "測試餐廳",
                "source_type": "dish_display",
                "confidence": 0.88,
                "categories": [{"name": "現場菜色", "items": [{"name": "炒高麗菜", "price": None}]}],
                "warnings": ["價格未顯示"],
            }, ensure_ascii=False) + "\n```"

        result = menu_vision.analyze_menu_image(b"fake-jpeg", "image/jpeg", vision_func=fake_vision)
        self.assertTrue(captured["image_url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(result["restaurant_name"], "測試餐廳")
        self.assertEqual(result["categories"][0]["items"][0]["name"], "炒高麗菜")

    def test_rejects_non_image_and_empty_result(self):
        with self.assertRaisesRegex(ValueError, "僅支援"):
            menu_vision.analyze_menu_image(b"x", "text/plain", vision_func=lambda *args, **kwargs: "{}")
        with self.assertRaisesRegex(ValueError, "沒有辨識到"):
            menu_vision.analyze_menu_image(b"x", "image/png", vision_func=lambda *args, **kwargs: "{}")

    def test_unparsable_reply_is_not_reported_as_an_empty_photo(self):
        """解析失敗與「照片裡沒有菜單」不能共用同一句話。

        兩者的修法相反：一個要去看模型到底吐了什麼，一個要換張照片。這個專案
        已經在「解析把讀好的東西扔掉、看起來卻像模型爛」上吃過一次虧。
        """
        value, ok = menu_vision._extract_json_document("模型今天只想聊天，沒有給 JSON")
        self.assertEqual(value, {})
        self.assertFalse(ok)

        # 字面上的 {} 是解析成功的空物件，不能被當成解析失敗
        value, ok = menu_vision._extract_json_document("{}")
        self.assertEqual(value, {})
        self.assertTrue(ok)

        value, ok = menu_vision._extract_json_document('```json\n{"categories": []}\n```')
        self.assertEqual(value, {"categories": []})
        self.assertTrue(ok)

    def test_accepts_common_alternate_model_schemas(self):
        dict_categories = menu_vision.normalize_vision_result({
            "categories": {
                "飯類": [{"item_name": "雞腿飯", "amount": "$120"}],
                "飲料": ["紅茶 $30"],
            }
        })
        self.assertEqual(dict_categories["categories"][0]["items"][0]["name"], "雞腿飯")
        self.assertEqual(dict_categories["categories"][1]["items"][0]["price"], 30.0)

        top_level_list = menu_vision.normalize_vision_result([{"dish": "牛肉湯", "cost": 100}])
        self.assertEqual(top_level_list["categories"][0]["items"][0]["price"], 100.0)

    def test_retries_with_simpler_schema_when_first_pass_is_empty(self):
        responses = iter([
            '{"categories":[]}',
            '[{"name":"鍋燒意麵","price":90}]',
        ])

        def fake_vision(*args, **kwargs):
            return next(responses)

        result = menu_vision.analyze_menu_image(b"image", "image/jpeg", "小店", vision_func=fake_vision)
        self.assertEqual(result["restaurant_name"], "小店")
        self.assertEqual(result["categories"][0]["items"][0]["name"], "鍋燒意麵")

    def test_second_pass_verification_replaces_inaccurate_draft(self):
        responses = iter([
            '{"restaurant_name":"麥當勞","categories":[{"name":"主餐","items":'
            '[{"name":"大麥克克","price":99},{"name":"麥香雞","price":50,"chili_count":1}]}]}',
            '{"restaurant_name":"麥當勞","categories":[{"name":"主餐","items":'
            '[{"name":"大麥克","price":80},{"name":"麥香雞","price":49,"spice_level":2}]}]}',
        ])

        result = menu_vision.analyze_menu_image(
            b"image",
            "image/jpeg",
            vision_func=lambda *args, **kwargs: next(responses),
        )
        self.assertEqual(
            [item["name"] for item in result["categories"][0]["items"]],
            ["大麥克", "麥香雞"],
        )
        self.assertEqual(result["categories"][0]["items"][1]["chiliCount"], 1)
        self.assertEqual(result["categories"][0]["items"][1]["spiceLevel"], 2)

    def test_persisted_document_retains_categories(self):
        document = menu_vision.to_persisted_document({
            "restaurant_name": "店",
            "categories": [{"name": "飲料", "items": [{"name": "紅茶", "price": 30.0}]}],
        })
        self.assertEqual(document["menu_items"][0]["category"], "飲料")
        self.assertEqual(document["schemaVersion"], 2)
        self.assertTrue(document["confirmedAt"])

    def test_exif_applied_and_large_image_is_one_region_by_default(self):
        """切塊預設關閉，所以大圖也只回一塊。EXIF 轉正仍要生效。"""
        image = Image.new("RGB", (2000, 1800), "white")
        exif = Image.Exif()
        exif[274] = 1
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", exif=exif)
        _, regions, size = menu_vision.prepare_image_regions(buffer.getvalue())
        self.assertEqual(max(size), menu_vision.TARGET_LONG_SIDE)
        self.assertEqual(size[0] / size[1], 2000 / 1800)   # 長寬比不變
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["id"], "full")
        self.assertEqual(regions[0]["box"], [0, 0, size[0], size[1]])

    def test_tiling_still_available_behind_the_flag(self):
        """切塊沒有刪掉，只是預設不走。VISION_TILES=1 要能拿回 2x2 重疊切塊。"""
        image = Image.new("RGB", (2000, 1800), "white")
        buffer = io.BytesIO()
        image.save(buffer, "JPEG")
        with mock.patch.dict(os.environ, {"VISION_TILES": "1"}):
            _, regions, size = menu_vision.prepare_image_regions(buffer.getvalue())
        self.assertEqual(len(regions), 4)
        self.assertEqual(regions[0]["box"][0:2], [0, 0])
        self.assertEqual(regions[3]["box"][2:4], list(size))
        # 相鄰兩塊要重疊，招牌橫跨中線時才不會被切斷
        self.assertLess(regions[1]["box"][0], regions[0]["box"][2])

    def test_every_image_is_normalised_to_the_same_long_side(self):
        """小圖放大、大圖縮小，都收斂到 TARGET_LONG_SIDE。

        2600 是量出來的：guoshao_6col（原圖 910px）正規化到 2000 時價格正確率
        54.5%，到 2600 變成 100%。內插沒有增加資訊，變好是因為文字在模型固定
        的圖片 token 預算裡佔到更多 token。
        """
        image = Image.new("RGB", (841, 607), "white")
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        _, regions, size = menu_vision.prepare_image_regions(buffer.getvalue())
        self.assertEqual(max(size), menu_vision.TARGET_LONG_SIDE)
        self.assertEqual(len(regions), 1)

        big = Image.new("RGB", (4032, 3024), "white")
        buf2 = io.BytesIO()
        big.save(buf2, "JPEG")
        _, _, big_size = menu_vision.prepare_image_regions(buf2.getvalue())
        self.assertEqual(max(big_size), menu_vision.TARGET_LONG_SIDE)


    def test_dense_image_is_read_in_a_single_call(self):
        """整條流程只打一次 API，而且送的是整張圖。

        這裡曾經釘的是「總覽 → 4 塊並行 → 校對」六次呼叫。四個 eval 案例實測
        那套架構是在用呼叫次數補償解析度不足，換成單次呼叫後召回與精確持平、
        價格正確率反而從 86.1% 升到 96.3%。
        """
        image = Image.new("RGB", (2000, 1800), "white")
        buffer = io.BytesIO()
        image.save(buffer, "JPEG")
        calls = []

        def fake_vision(prompt, image_url, model=None, timeout=0, temperature=None):
            calls.append((prompt, image_url, model, temperature))
            return json.dumps({
                "restaurant_name": "犇頂牛排",
                "categories": [{"title": "排餐", "items": [
                    {"dish": "犇頂牛排", "price": 230},
                    {"dish": "菲力牛排", "price": 360},
                ]}],
            }, ensure_ascii=False)

        result = menu_vision.analyze_menu_image(
            buffer.getvalue(), "image/jpeg", "東海愛將", vision_func=fake_vision
        )

        self.assertEqual(len(calls), 1)
        self.assertIsInstance(calls[0][1], str)
        self.assertEqual(calls[0][2], menu_vision.DEFAULT_OCR_MODEL)
        self.assertEqual(calls[0][3], 0)
        self.assertIn("這是整張菜單的完整照片", calls[0][0])
        self.assertEqual(result["detected_restaurant_name"], "犇頂牛排")
        self.assertTrue(result["identityConflict"])
        self.assertEqual(result["quality"]["priceCoverage"], 1.0)
        self.assertEqual(result["conflicts"], [])

    def test_analyze_preserves_printed_chili_evidence_per_item(self):
        buffer = io.BytesIO()
        Image.new("RGB", (128, 128), "white").save(buffer, "PNG")

        def fake_vision(prompt, **kwargs):
            self.assertIn("辣椒圖示", prompt)
            self.assertIn("chili_count", prompt)
            self.assertIn("spice_level", prompt)
            return json.dumps({"categories": [{"title": "主餐", "items": [
                {"dish": "五更腸旺", "price": 380, "chili_count": 2},
                {"dish": "紫香茄腸煲", "price": 420, "spice_level": 0},
                {"dish": "紫香茄腸煲 🌶️", "price": 420, "spice_level": 0},
                {"dish": "炒高麗菜", "price": 200, "chili_count": None, "spice_level": None},
                {"dish": "番茄炒蛋", "price": 220, "chili_count": False, "spice_level": "0"},
                {"dish": "鮮蝦粉絲煲", "price": 420, "chili_count": 9, "spice_level": True},
                {"dish": "麻辣肚絲", "price": 360, "chili_count": "1", "spice_level": 4},
            ]}]}, ensure_ascii=False)

        result = menu_vision.analyze_menu_image(buffer.getvalue(), "image/png", vision_func=fake_vision)
        expected = [
            {"name": "五更腸旺", "price": 380, "chiliCount": 2},
            {"name": "紫香茄腸煲", "price": 420, "chiliCount": 1},
            {"name": "炒高麗菜", "price": 200},
            {"name": "番茄炒蛋", "price": 220, "spiceLevel": 0},
            {"name": "鮮蝦粉絲煲", "price": 420},
            {"name": "麻辣肚絲", "price": 360, "chiliCount": 1, "spiceLevel": 4},
        ]
        self.assertEqual(_without_price_info(result["categories"][0]["items"]), expected)
        self.assertEqual(_without_price_info(menu_vision.to_persisted_document(result)["menu_items"]), [
            {**item, "category": "主餐"} for item in expected
        ])
        self.assertTrue(all(
            item["priceInfo"]["status"] == "fixed" for item in result["categories"][0]["items"]
        ))

    def test_falls_back_to_verify_model_when_ocr_model_is_unavailable(self):
        """主要 OCR 模型掛掉要能降級，而且不能假裝成高信心結果。"""
        image = Image.new("RGB", (900, 800), "white")
        buffer = io.BytesIO()
        image.save(buffer, "JPEG")
        seen = []

        def fake_vision(prompt, image_url, model=None, timeout=0, temperature=None):
            seen.append(model)
            if len(seen) == 1:
                raise RuntimeError("model API request failed: HTTP 500")
            return json.dumps({
                "restaurant_name": "斗六門當歸鴨",
                "categories": [{"title": "主食", "items": [{"dish": "鴨肉飯", "price": 40}]}],
            }, ensure_ascii=False)

        with mock.patch.dict(os.environ, {"VISION_MODEL": "broken-model",
                                          "VISION_VERIFY_MODEL": "backup-model"}):
            result = menu_vision.analyze_menu_image(
                buffer.getvalue(), "image/jpeg", vision_func=fake_vision
            )

        self.assertEqual(seen, ["broken-model", "backup-model"])
        self.assertTrue(result["quality"]["modelFallback"])
        self.assertLessEqual(result["quality"]["score"], 0.7)
        self.assertEqual(result["detected_restaurant_name"], "斗六門當歸鴨")


    def test_human_can_correct_ocr_name_and_price_before_confirmation(self):
        result = {
            "categories": [{"name": "飯類", "items": [
                {"name": "豬肝飯", "price": 80},
                {"name": "雞腿飯", "price": None},
            ]}],
            "quality": {"itemCount": 2, "priceCoverage": 0.5},
            "conflicts": [{"candidates": ["豬肝飯", "豬腳飯"], "resolved": False}],
        }
        correction = menu_vision.apply_manual_correction(result, "把豬肝飯改成豬腳飯")
        self.assertIn("豬腳飯", correction["message"])
        self.assertEqual(result["categories"][0]["items"][0]["name"], "豬腳飯")
        self.assertTrue(result["conflicts"][0]["resolved"])
        menu_vision.apply_manual_correction(result, "把雞腿飯價格改成90")
        self.assertEqual(result["categories"][0]["items"][1]["price"], 90)
        self.assertEqual(result["quality"]["priceCoverage"], 1.0)
        self.assertTrue(result["quality"]["humanReviewed"])
        persisted = menu_vision.to_persisted_document(result)
        self.assertEqual(len(persisted["manualCorrections"]), 2)

    def test_human_can_correct_by_preview_number(self):
        result = {"categories": [{"name": "飯類", "items": [
            {"name": "排骨飯", "price": 90}, {"name": "豬肝飯", "price": 80}
        ]}]}
        preview = menu_vision.format_menu_preview(result)
        self.assertIn("2. [飯類] 豬肝飯", preview)
        menu_vision.apply_manual_correction(result, "改 2 菜名 豬腳飯")
        self.assertEqual(result["categories"][0]["items"][1]["name"], "豬腳飯")
        menu_vision.apply_manual_correction(result, "改 2 價格 95")
        self.assertEqual(result["categories"][0]["items"][1]["price"], 95)

    def test_human_can_review_exact_chili_count_and_explicit_spice_level(self):
        item = {"name": "五更腸旺", "price": 380, "chiliCount": 1}
        result = {"categories": [{"name": "主餐", "items": [item]}]}
        menu_vision.apply_manual_correction(result, "改 1 辣椒 2")
        self.assertIn("2 個辣椒", menu_vision.format_menu_preview(result))
        menu_vision.apply_manual_correction(result, "改 1 辣度 3")
        self.assertEqual((item["chiliCount"], item["spiceLevel"]), (2, 3))
        with self.assertRaisesRegex(ValueError, "辣度請填"):
            menu_vision.apply_manual_correction(result, "改 1 辣度 6")
        self.assertEqual(item["spiceLevel"], 3)
        menu_vision.apply_manual_correction(result, "改 1 辣椒 0")
        self.assertNotIn("chiliCount", item)
        self.assertEqual(item["spiceLevel"], 3)
        menu_vision.apply_manual_correction(result, "改 1 辣度 不明")
        self.assertNotIn("spiceLevel", item)

    def test_natural_correction_with_plain_change_word_is_detected(self):
        self.assertTrue(menu_vision.looks_like_manual_correction("特製炒醬麵 改特製炸醬麵"))
        result = {"categories": [{"name": "麵類", "items": [{"name": "特製炒醬麵", "price": 80}]}]}
        menu_vision.apply_manual_correction(result, "特製炒醬麵 改特製炸醬麵")
        self.assertEqual(result["categories"][0]["items"][0]["name"], "特製炸醬麵")

    def test_unique_fuzzy_ocr_name_can_be_corrected_without_number(self):
        result = {"categories": [{"name": "麵類", "items": [
            {"name": "特製炒將麵", "price": 80},
            {"name": "牛肉湯麵", "price": 100},
        ]}]}
        correction = menu_vision.apply_manual_correction(result, "把特製炒醬麵改成特製炸醬麵")
        self.assertEqual(result["categories"][0]["items"][0]["name"], "特製炸醬麵")
        self.assertIn("近似品名", correction["message"])

    def test_unknown_manual_correction_does_not_mutate_menu(self):
        result = {"categories": [{"name": "飯類", "items": [{"name": "排骨飯", "price": 90}]}]}
        with self.assertRaisesRegex(ValueError, "找不到品項"):
            menu_vision.apply_manual_correction(result, "把豬肝飯改成豬腳飯")
        self.assertEqual(result["categories"][0]["items"][0]["name"], "排骨飯")


if __name__ == "__main__":
    unittest.main()


class ThinkingModelResponseTests(unittest.TestCase):
    """thinking model 的 content 可能是空的，答案留在 reasoning_content。

    Ornith-397B（vibe／nemotron-3-ultra）實測回一句 {"ok":1} 就燒掉 208 個
    completion token。推理吃光預算時 content 會空，整個切塊白跑。
    """

    class FakeResponse(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *args): return False

    def _reply(self, message):
        return json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]})

    def _call(self, message, **kwargs):
        import ollama_fuc

        # API_BASE_URL 在 import 當下就從環境變數定案。開發機有 .env 所以看不出
        # 問題，CI 沒有 .env 時它是空字串，_api_chat 組出來的網址變成
        # 「/chat/completions」，request.Request 在 urlopen 被 mock 到之前就先
        # 因為缺少 scheme 而拋 ValueError。
        with mock.patch.object(
            ollama_fuc, "API_BASE_URL", "https://api.invalid/v1"
        ), mock.patch.object(
                ollama_fuc.request, "urlopen",
                return_value=self.FakeResponse(self._reply(message).encode("utf-8")),
            ):
            return ollama_fuc._api_chat([{"role": "user", "content": "x"}], "m", **kwargs)

    def test_uses_reasoning_content_when_it_carries_the_json(self):
        text = self._call(
            {"content": "", "reasoning_content": '想一下…最後給 {"categories":[]}'},
            allow_reasoning_fallback=True,
        )
        # 比對解析後的值而不是原始字串：抽取那一段現在會把 JSON 解析後重新
        # 序列化，逗號後多一個空格就會讓字面比對失敗，但那不是行為變更。
        self.assertEqual(json.loads(text), {"categories": []})

    def test_still_raises_when_reasoning_has_no_json(self):
        """沒有 JSON 就要照樣拋錯——呼叫端靠這個例外降級到備用模型。"""
        with self.assertRaisesRegex(RuntimeError, "empty content"):
            self._call(
                {"content": "", "reasoning_content": "我需要再想想這張圖片"},
                allow_reasoning_fallback=True,
            )

    def test_chat_path_never_returns_raw_thinking(self):
        """對話那條路不開這個後備，否則使用者會看到思考過程而不是回覆。"""
        with self.assertRaisesRegex(RuntimeError, "empty content"):
            self._call({"content": "", "reasoning_content": '思考中 {"a":1}'})

    def test_json_mode_forces_named_tool_and_retries_empty_content_once(self):
        import ollama_fuc

        first = self._reply({
            "content": "",
            "tool_calls": [{
                "type": "function",
                "function": {"name": "鍋燒類", "arguments": "{}"},
            }],
            "reasoning_content": "仍在逐項辨識",
        })
        second = self._reply({
            "content": "",
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "submit_menu_json",
                    "arguments": '{"categories":[]}',
                },
            }],
            "reasoning_content": "done",
        })
        responses = [
            self.FakeResponse(first.encode("utf-8")),
            self.FakeResponse(second.encode("utf-8")),
        ]

        with mock.patch.object(
            ollama_fuc.request, "urlopen", side_effect=responses
        ) as urlopen:
            text = ollama_fuc._api_chat(
                [{"role": "user", "content": "x"}],
                "ornith-35b",
                allow_reasoning_fallback=True,
                json_mode=True,
            )

        self.assertEqual(text, '{"categories":[]}')
        self.assertEqual(urlopen.call_count, 2)
        for call in urlopen.call_args_list:
            payload = json.loads(call.args[0].data.decode("utf-8"))
            self.assertEqual(
                payload["tool_choice"]["function"]["name"],
                "submit_menu_json",
            )
            self.assertEqual(
                payload["tools"][0]["function"]["name"],
                "submit_menu_json",
            )
            tool_properties = payload["tools"][0]["function"]["parameters"]["properties"]
            dish_properties = tool_properties["menu_items"]["items"]["properties"]
            self.assertEqual(dish_properties["chili_count"]["minimum"], 1)
            self.assertEqual(dish_properties["spice_level"]["minimum"], 0)

    def test_json_mode_stops_after_one_empty_retry(self):
        import ollama_fuc

        empty = self._reply({"content": "", "reasoning_content": "沒有完整 JSON"})
        responses = [
            self.FakeResponse(empty.encode("utf-8")),
            self.FakeResponse(empty.encode("utf-8")),
        ]
        with mock.patch.object(
            ollama_fuc.request, "urlopen", side_effect=responses
        ) as urlopen:
            with self.assertRaisesRegex(RuntimeError, "after 2 attempt"):
                ollama_fuc._api_chat(
                    [{"role": "user", "content": "x"}],
                    "ornith-35b",
                    allow_reasoning_fallback=True,
                    json_mode=True,
                )
        self.assertEqual(urlopen.call_count, 2)

    def test_plain_chat_payload_does_not_enable_json_or_tool_constraints(self):
        import ollama_fuc

        response = self.FakeResponse(self._reply({"content": "一般回答"}).encode("utf-8"))
        with mock.patch.object(ollama_fuc.request, "urlopen", return_value=response) as urlopen:
            self.assertEqual(
                ollama_fuc._api_chat([{"role": "user", "content": "x"}], "m"),
                "一般回答",
            )
        payload = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertNotIn("tool_choice", payload)
        self.assertNotIn("tools", payload)

    def test_vision_chat_adds_json_system_instruction(self):
        import ollama_fuc

        with mock.patch.object(ollama_fuc, "_api_chat", return_value='{"ok":true}') as api_chat:
            ollama_fuc.vision_chat("讀取菜單", "data:image/jpeg;base64,AA==", model="ornith-35b")

        messages = api_chat.call_args.args[0]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("submit_menu_json", messages[0]["content"])
        self.assertTrue(api_chat.call_args.kwargs["json_mode"])


class GatewayTimeoutRetryTests(unittest.TestCase):
    """閘道逾時（HTTP 524／504）自動重送。

    學校 API 前面的閘道約 125 秒就回 524，但伺服器會把結果算完並快取，所以同一個
    請求晚一點再送通常幾秒就回來。實測第七項、5.5 與 B′ 收據中第一次呼叫就 524 的
    73 次：第 1 次重送成功 48 次、第 2 次再成功 16 次，合計 64/73（88%）。所以 524
    不該被當成「模型不可用」而直接降級到備用模型，更不該要使用者自己重新上傳。

    這幾項在 2026-11-28 的 log.txt 裡記為新增（431 項＝原 426＋5），但只有產品程式
    推上 GitHub，測試留在本機（實測 422 項）。這裡補回來，並釘住重送只對閘道逾時
    生效這件事。
    """

    def setUp(self):
        self.waits = []

    def _sleep(self, seconds):
        self.waits.append(seconds)

    def test_retries_gateway_timeout_then_succeeds(self):
        calls = []

        def vision(prompt, **kwargs):
            calls.append(kwargs.get("model"))
            if len(calls) == 1:
                raise RuntimeError("model API request failed: HTTP 524 <html>timeout</html>")
            return "{}"

        # clear=True 讓兩個環境變數回到預設值（重送 2 次、等 60 秒）
        with mock.patch.dict(os.environ, {}, clear=True):
            out = menu_vision._call_vision(vision, "p", "u", model="primary", sleep=self._sleep)

        self.assertEqual(out, "{}")
        self.assertEqual(calls, ["primary", "primary"], "重送要用同一個模型")
        self.assertEqual(self.waits, [60.0], "預設等待只驗證過 60 秒")

    def test_raises_after_retries_exhausted(self):
        calls = []

        def vision(prompt, **kwargs):
            calls.append(1)
            raise RuntimeError("model API request failed: HTTP 504")

        env = {"VISION_GATEWAY_RETRIES": "2", "VISION_GATEWAY_RETRY_WAIT": "0"}
        with mock.patch.dict(os.environ, env, clear=False):
            with self.assertRaises(RuntimeError):
                menu_vision._call_vision(vision, "p", "u", model="primary", sleep=self._sleep)

        self.assertEqual(len(calls), 3, "第一次加兩次重送")
        self.assertEqual(self.waits, [0.0, 0.0])

    def test_does_not_retry_non_gateway_errors(self):
        """401、解析失敗這類錯誤重送也不會變，要立刻往上丟給降級邏輯。"""
        calls = []

        def vision(prompt, **kwargs):
            calls.append(1)
            raise RuntimeError('model API request failed: HTTP 401 {"type":"expired_key"}')

        with mock.patch.dict(os.environ, {"VISION_GATEWAY_RETRY_WAIT": "0"}, clear=False):
            with self.assertRaises(RuntimeError):
                menu_vision._call_vision(vision, "p", "u", model="primary", sleep=self._sleep)

        self.assertEqual(len(calls), 1)
        self.assertEqual(self.waits, [])

    def test_retries_can_be_disabled(self):
        calls = []

        def vision(prompt, **kwargs):
            calls.append(1)
            raise RuntimeError("model API request failed: HTTP 524")

        with mock.patch.dict(os.environ, {"VISION_GATEWAY_RETRIES": "0"}, clear=False):
            with self.assertRaises(RuntimeError):
                menu_vision._call_vision(vision, "p", "u", model="primary", sleep=self._sleep)

        self.assertEqual(len(calls), 1)
        self.assertEqual(self.waits, [])

    def test_analyze_recovers_from_gateway_timeout_without_model_fallback(self):
        """整條流程能從 524 恢復，而且不算成「改用備用模型」。

        重送成功就不該觸發降級：降級會把 quality 分數壓到 0.7 並附上警告，
        等於把一次可自動恢復的逾時說成主要模型壞掉。
        """
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buffer, "PNG")
        calls = []
        payload = json.dumps(
            {"restaurant_name": "小店",
             "categories": [{"name": "麵", "items": [{"dish": "乾麵", "price": 45}]}]},
            ensure_ascii=False,
        )

        def vision(prompt, **kwargs):
            calls.append(kwargs.get("model"))
            if len(calls) == 1:
                raise RuntimeError("model API request failed: HTTP 524")
            return payload

        env = {
            "VISION_MODEL": "primary",
            "VISION_VERIFY_MODEL": "backup",
            "VISION_GATEWAY_RETRY_WAIT": "0",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            result = menu_vision.analyze_menu_image(
                buffer.getvalue(), "image/png", vision_func=vision
            )

        self.assertEqual(result["categories"][0]["items"][0]["name"], "乾麵")
        self.assertEqual(calls[:2], ["primary", "primary"], "重送不該換成備用模型")
        self.assertFalse(result["quality"]["modelFallback"])
        self.assertEqual(
            [w for w in result["warnings"] if "無法使用" in w], [],
            "自動恢復的逾時不該留下降級警告",
        )
