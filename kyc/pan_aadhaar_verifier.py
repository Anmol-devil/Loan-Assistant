from forensics.image_forensics import verify_kyc_portrait_is_human

"""Backward-compatible facade re-exporting kyc.kyc_utils, kyc.pan, and kyc.aadhar."""
from kyc.aadhar import (
    _extract_12_digit_uid,
    _has_12_digit_uid_pattern,
    _verify_aadhaar_document,
    verify_aadhaar_card,
)
from kyc.kyc_utils import (
    ADDRESS_COMPOUND_WORDS,
    COMMON_INDIAN_NAME_PARTS,
    _clean_indian_address_ocr,
    _split_concatenated_indian_name,
    preprocess_id_card_image_for_ocr,
)
from kyc.pan import (
    PAN_ENTITY_MAP,
    _heal_and_extract_pan,
    _verify_pan_card_document,
    verify_pan_card,
)

__all__ = [
    "PAN_ENTITY_MAP",
    "COMMON_INDIAN_NAME_PARTS",
    "ADDRESS_COMPOUND_WORDS",
    "preprocess_id_card_image_for_ocr",
    "_heal_and_extract_pan",
    "_split_concatenated_indian_name",
    "_clean_indian_address_ocr",
    "_verify_pan_card_document",
    "verify_pan_card",
    "_extract_12_digit_uid",
    "_has_12_digit_uid_pattern",
    "_verify_aadhaar_document",
    "verify_aadhaar_card",
]