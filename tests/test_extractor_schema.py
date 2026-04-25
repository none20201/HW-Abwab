import pytest

from receipt_pipeline.extractor import ReceiptExtractor
from receipt_pipeline.schemas import ReceiptFields
from receipt_pipeline.utils import LLMExtractionError


class FakeLLMClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.model_name = "fake-llm"

    def complete(self, prompt: str) -> str:
        assert "Receipt STR" in prompt
        return self.response


def test_extractor_validates_plain_json_response() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"ACME","address":"Main St","date":"2024-01-01","total":"12.50"}'
        )
    )

    result = extractor.extract_from_str("ACME 12.50")

    assert result.company == "ACME"
    assert result.total == "12.50"


def test_extractor_cleans_wrapped_json_response() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            "Here is the result:\n```json\n{\"fields\": {\"company\": \"ACME\", \"address\": \"Main St\", \"date\": \"2024-01-01\", \"total\": \"12.50\"}}\n```"
        )
    )

    result, metadata = extractor.extract_with_metadata("ACME 12.50")

    assert result.company == "ACME"
    assert metadata["warnings"]


def test_extractor_raises_for_invalid_schema() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient('{"company":"ACME","address":"Main St"}')
    )

    with pytest.raises(LLMExtractionError):
        extractor.extract_from_str("ACME 12.50")


def test_extractor_refines_company_from_header_when_llm_returns_domain() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"OJEGROUP.COM","address":"NO 2 & 4, JALAN BAYU 4","date":"15/01/2019","total":"193.00"}'
        )
    )

    result, metadata = extractor.extract_with_metadata(
        "tan chay yee\n"
        "OJC MARKETING SDN BHD\n"
        "NO 2 & 4, JALAN BAYU 4,\n"
        "Email: ng@ojegroup.com\n"
        "TOTAL: 193.00"
    )

    assert result.company == "OJC MARKETING SDN BHD"
    assert any("Company field was replaced" in warning for warning in metadata["warnings"])


def test_extractor_prefers_pre_invoice_header_company_and_repairs_future_year() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"GOGIANT ENGINEERING (i) SDN BHD","address":"NO.S8 JALAN PERMAS 96","date":"09/02/2078","total":"436.20"}'
        )
    )

    result, metadata = extractor.extract_with_metadata(
        "PERNIAGAAN ZHENG HU!\n"
        "NO.S8 JALAN PERMAS 96\n"
        "SIMPLIFIED TAX INVOICE\n"
        "GOGIANT ENGINEERING (i) SDN BHD\n"
        "Time: Date. 09/02/2078 08:32:00\n"
        "Total (RM): 436.20"
    )

    assert result.company == "PERNIAGAAN ZHENG HUI"
    assert result.date == "09/02/2018"
    assert any("Company field was replaced" in warning for warning in metadata["warnings"])
    assert any("Date field year was adjusted" in warning for warning in metadata["warnings"])


def test_extractor_refines_total_and_address_from_str() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"SWC ENTERPRISE SDN BHD","address":"Level 6, Bangunan TH (GST ID No: 000504664064)","date":"18/01/2018","total":"RM 8.45"}'
        )
    )

    result, metadata = extractor.extract_with_metadata(
        "GERBANG ALAF RESTAURANTS SDN BHD\n"
        "LEVEL 6, BANGUNAN TH, DAMANSARA UPTOWN3\n"
        "NO.3, JALAN SS21/39, 47400 PETALING JAYA SELANGOR\n"
        "GST ID No: 000504664064\n"
        "TOTAL AMOUNT 8.00\n"
        "CASH 10.00"
    )

    assert result.address == "LEVEL 6, BANGUNAN TH, DAMANSARA UPTOWN3, NO. 3, JALAN SS21/39, 47400 PETALING JAYA SELANGOR"
    assert result.total == "8.00"
    assert any("Address field was replaced" in warning for warning in metadata["warnings"])
    assert any("Total field was replaced" in warning for warning in metadata["warnings"])


def test_extractor_prefers_total_amount_over_total_gst_and_amount_due() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"PERNIAGAAN ZHENG HUI","address":"NO.S8 JALAN PERMAS 96","date":"09/02/2018","total":"24.69"}'
        )
    )

    result, metadata = extractor.extract_with_metadata(
        "PERNIAGAAN ZHENG HUI\n"
        "Date. 09/02/2018 08:32:00\n"
        "Total GST (RM) 24.69\n"
        "Total (RM) 436.20\n"
        "Cash : 436.20\n"
        "Change (RM) : 0.00"
    )

    assert result.total == "436.20"
    assert any("Total field was replaced" in warning for warning in metadata["warnings"])


def test_extractor_cleans_textual_date_and_repairs_impossible_numeric_date() -> None:
    textual_extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"OLD TOWN KOPITIAM","address":"Check: 37617 Cover: 1","date":"22 Mar 18 12:44:00 PM","total":"30.24"}'
        )
    )
    impossible_extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"SWC ENTERPRISE SDN BHD","address":"8210, Jalan Tigk Permai","date":"92/01/2018","total":"46.90"}'
        )
    )

    textual_result, _ = textual_extractor.extract_with_metadata(
        "OLD TOWN KOPITIAM\n"
        "22 Mar 18 12:44:00 PM\n"
        "Amount Due 30.25"
    )
    impossible_result, metadata = impossible_extractor.extract_with_metadata(
        "SWC ENTERPRISE SDN BHD\n"
        "92/01/2018 Cashier: 25\n"
        "POTAL AMGUNT 4.20\n"
        "CHANGE Case 46.90 50.20"
    )

    assert textual_result.date == "22 MAR 18"
    assert impossible_result.date == "02/01/2018"
    assert impossible_result.total == "4.20"
    assert any("Date field day/month was adjusted" in warning for warning in metadata["warnings"])


def test_extractor_uses_short_header_location_as_address_candidate() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"Old Town Kopitiam Sdn Bhd (716269-X)","address":"Check: 37617 Cover: 1","date":"22 Mar 18 12:44:00 PM","total":"30.24"}'
        )
    )

    result, metadata = extractor.extract_with_metadata(
        "OLDTOWN WHITE COFFEE\n"
        "Old Town Kopitiam Sdn Bhd (716269-X)\n"
        "Sri Rampai\n"
        "Tel: 03-4148 1876\n"
        "Check :37617 Cover: 1\n"
        "Amount Due 30.25"
    )

    assert result.address == "Sri Rampai"
    assert any("Address field was replaced" in warning for warning in metadata["warnings"])


def test_extractor_cleans_noisy_header_company_phrase() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"LANGOR DARULEHSANWASY","address":"JALAN STATIONERY, NO. HENG 53","date":"27/01/2018","total":"27.35"}'
        )
    )

    result, metadata = extractor.extract_with_metadata(
        "TEO NO. HENG 53, JALAN STATIONERY (00 Nee 7M BATANG fp & BERSUNTAT BOOKS\n"
        "LANGOR DARULEHSANWASY\n"
        "Receipt No.: C$1801/27175 Date: 27/01/2018\n"
        "TOTAL : 27.35"
    )

    assert result.company == "TEO HENG STATIONERY & BOOKS"
    assert any("Company field was replaced" in warning for warning in metadata["warnings"])


def test_extractor_merges_company_continuation_line_and_repairs_common_ocr_typos() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"SECURE PARKING","address":"Riverwalk Village Batu 3, Jalan Ipoh 51200 KL.","date":"2018-01-01","total":"5.00"}'
        )
    )

    result, metadata = extractor.extract_with_metadata(
        "SECURE PARKING\n"
        "CORPORATION S/B\n"
        "Riverwalk Village\n"
        "Date: 01/01/2018\n"
        "TOTAL: 5.00"
    )

    assert result.company == "SECURE PARKING CORPORATION S/B"
    assert any("Company field was replaced" in warning for warning in metadata["warnings"])

    assert ReceiptExtractor._clean_company_text("SWC ENTERPRISE SDN BAD") == "SWC ENTERPRISE SDN BHD"
    assert ReceiptExtractor._clean_company_text("CROSS CHANNEL NEFWORK SDN. BHD") == "CROSS CHANNEL NETWORK SDN BHD"


def test_extractor_expands_company_suffix_match_to_full_header_name() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"RESTAURANTS SDN BHD","address":"Level 6, Bangunan TH, Damansara Uptown3","date":"18 / 01 / 2018","total":"38.90"}'
        )
    )

    result, metadata = extractor.extract_with_metadata(
        "GERBANG ALAF RESTAURANTS SDN BHD\n"
        "LEVEL 6, BANGUNAN TH, DAMANSARA UPTOWN3\n"
        "NO.3, JALAN SS21/39, 47400 PETALING JAYA SELANGOR\n"
        "TOTAL 38.90"
    )

    assert result.company == "GERBANG ALAF RESTAURANTS SDN BHD"
    assert result.date == "18/01/2018"
    assert any("Company field was replaced" in warning for warning in metadata["warnings"])


def test_extractor_skips_alias_noise_before_collecting_header_address() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"Gerbang Alaf Restaurants Sdn Bhd","address":"formerly known as","date":"18/01/2018","total":"38.90"}'
        )
    )

    result, metadata = extractor.extract_with_metadata(
        "Gerbang Alaf Restaurants Sdn Bhd\n"
        "(65351-M)\n"
        "formerly known as\n"
        "Golden Arches Restaurants Sdn Bhd\n"
        "Licensee of McDonald's\n"
        "Level 6, Bangunan TH, Damansara Uptown3\n"
        "No.3, Jalan SS21/39,47406 Petaling Jaya\n"
        "Selangor\n"
        "GST ID No: 000504664064\n"
        "TakeOut Total 38.90"
    )

    assert result.address == "Level 6, Bangunan TH, Damansara Uptown3, NO. 3, Jalan SS21/39, 47406 Petaling Jaya, Selangor"
    assert any("Address field was replaced" in warning for warning in metadata["warnings"])


def test_extractor_cleans_common_address_ocr_noise() -> None:
    cleaned = ReceiptExtractor._clean_address_text(
        "Bs fio. 5-7, Jalan Mahagoni 7 / 1, Sekysen 4, Bandar Utama, 44300, Batang Kali, Selanger"
    )

    assert cleaned == "NO. 5-7, Jalan Mahagoni 7/1, SEKYSEN 4, Bandar Utama, 44300 Batang Kali, Selangor"


def test_refine_fields_with_header_str_upgrades_only_company_and_address() -> None:
    extractor = ReceiptExtractor(
        llm_client=FakeLLMClient(
            '{"company":"RESTAURANTS SDN BHD","address":"formerly known as","date":"18/01/2018","total":"38.90"}'
        )
    )
    fields = ReceiptFields(
        company="RESTAURANTS SDN BHD",
        address="formerly known as",
        date="18/01/2018",
        total="38.90",
    )

    refined_fields, warnings = extractor.refine_fields_with_header_str(
        "GERBANG ALAF RESTAURANTS SDN BHD\n"
        "formerly known as\n"
        "Level 6, Bangunan TH, Damansara Uptown3\n"
        "No.3, Jalan SS21/39,47400 Petaling Jaya\n"
        "Selangor\n"
        "TOTAL 38.90",
        fields,
    )

    assert refined_fields.company == "GERBANG ALAF RESTAURANTS SDN BHD"
    assert refined_fields.address == "Level 6, Bangunan TH, Damansara Uptown3, NO. 3, Jalan SS21/39, 47400 Petaling Jaya, Selangor"
    assert refined_fields.date == "18/01/2018"
    assert refined_fields.total == "38.90"
    assert warnings
