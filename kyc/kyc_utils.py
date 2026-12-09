import re
import cv2

COMMON_INDIAN_NAME_PARTS = (
    "KUMAR", "KUMARI", "GUPTA", "SHARMA", "VERMA", "VARMA", "SINGH", "YADAV",
    "PRASAD", "PRAKASH", "CHANDRA", "CHAND", "DAS", "DASS", "LAL", "DEVI",
    "KAUR", "KHAN", "ALI", "AHMAD", "AHMED", "HUSSAIN", "HUSAIN", "ANSARI",
    "MANDAL", "MISHRA", "MISRA", "TIWARI", "PANDEY", "DUBEY", "SHUKLA", "TRIPATHI",
    "PATEL", "SHAH", "MEHTA", "JAIN", "AGARWAL", "AGGARWAL", "GOYAL", "GOEL",
    "BANSAL", "BINDAL", "MITTAL", "JINDAL", "SINGHAL", "KANSAL", "TAYAL", "GARG",
    "ARORA", "KHANNA", "KAPOOR", "MALHOTRA", "BHATIA", "CHOPRA", "SETHI", "ANEJA",
    "TANEJA", "CHAWLA", "BAJAJ", "AHUJA", "DUA", "NAIR", "MENON", "PILLAI",
    "REDDY", "RAO", "NAIDU", "CHOWDHURY", "CHOUDHARY", "CHAUDHARY", "BOSE",
    "GHOSH", "SEN", "MUKHERJEE", "BANERJEE", "CHATTERJEE", "DASGUPTA", "SENGUPTA",
    "ROY", "RAY", "SAHU", "SAHOO", "BEHERA", "NAYAK", "PATIL", "PAWAR", "JADHAV",
    "SHINDE", "DESHMUKH", "KULKARNI", "JOSHI", "BHAT", "HEGDE", "SHETTY", "GOWDA",
    "RAJ", "RAM", "NATH", "PAL", "MAURYA", "CHAUHAN", "RATHORE", "TOMAR", "SOLANKI",
    "PARMAR", "ANKIT", "ASHOK", "ALOK", "RAHUL", "ROHIT", "AMIT", "SUMIT", "VIKAS",
    "DEEPAK", "SANJAY", "VIJAY", "AJAY", "MANOJ", "SUNIL", "ANIL", "SANDEEP",
)

ADDRESS_COMPOUND_WORDS = (
    "SOCIETY", "COLONY", "VILLA", "NAGAR", "VIHAR", "ENCLAVE", "APARTMENTS",
    "APARTMENT", "BLOCK", "SECTOR", "PHASE", "FLOOR", "ROAD", "MARG", "STREET",
    "LANE", "CHOWK", "PURAM", "BAGH", "PARK", "EXTENSION", "COMPLEX", "TOWER",
    "PLAZA", "HOUSE", "FLAT", "PLOT", "VILLAGE", "TEHSIL", "DISTRICT", "BALLABGARH",
    "FARIDABAD", "GURGAON", "GURUGRAM", "NOIDA", "GHAZIABAD", "DELHI", "HARYANA",
)


def preprocess_id_card_image_for_ocr(image_path: str) -> str:
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return image_path

    h, w = img_bgr.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1600:
        scale = 1500.0 / float(max_dim)
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    elif max_dim < 650:
        scale = 900.0 / float(max(1, max_dim))
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < 110.0:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2, sigmaY=1.2)
        img_bgr = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)

    out_path = f"{image_path}_fast_ocr.jpg"
    cv2.imwrite(out_path, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


def _split_concatenated_indian_name(raw_str: str) -> str:
    if not raw_str:
        return ""
    s_camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(raw_str))
    s = re.sub(r"[^A-Za-z\s\.]", " ", s_camel).upper()
    s = re.sub(r"\s+", " ", s).strip(" .")
    if not s:
        return ""

    sorted_parts = sorted(COMMON_INDIAN_NAME_PARTS, key=len, reverse=True)
    out_words = []
    for word in s.split():
        sub_tokens = [word]
        for _ in range(2):
            next_tokens = []
            for tok in sub_tokens:
                if len(tok) < 7:
                    next_tokens.append(tok)
                    continue
                matched = False
                for part in sorted_parts:
                    idx = tok.find(part)
                    if idx >= 3 and idx + len(part) == len(tok):
                        next_tokens.extend([tok[:idx], part])
                        matched = True
                        break
                    elif idx == 0 and len(tok) - len(part) >= 3:
                        next_tokens.extend([part, tok[len(part) :]])
                        matched = True
                        break
                    elif idx >= 3 and idx + len(part) <= len(tok) - 3:
                        next_tokens.extend([tok[:idx], part, tok[idx + len(part) :]])
                        matched = True
                        break
                if not matched:
                    next_tokens.append(tok)
            sub_tokens = next_tokens
        out_words.extend(sub_tokens)
    return " ".join(out_words).title()


def _clean_indian_address_ocr(raw_addr: str) -> str:
    if not raw_addr:
        return ""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(raw_addr))
    s = re.sub(r"^(?:Address|पता)\s*[:\-]?\s*", "", s, flags=re.I).strip()
    s = re.sub(
        r"^(?:S\s*/?\s*O|D\s*/?\s*O|W\s*/?\s*O|C\s*/?\s*O|Care\s+Of)\s*[:\-\.]?\s*[A-Za-z\s\.]{3,38}?,\s*",
        "",
        s,
        flags=re.I,
    )
    s = re.sub(r",\s*", ", ", s)
    s = re.sub(r"\s*-\s*(\d{6})\b", r" - \1", s)

    segments = [seg.strip() for seg in s.split(",") if seg.strip()]
    cleaned_segments = []

    for seg in segments:
        words = seg.split()
        expanded_words = []
        for w in words:
            w_up = w.upper()
            if len(w_up) >= 8 and w_up.isalpha():
                temp_tokens = [w_up]
                for _ in range(2):
                    nxt = []
                    for t in temp_tokens:
                        if len(t) < 7:
                            nxt.append(t)
                            continue
                        split_ok = False
                        for kw in sorted(ADDRESS_COMPOUND_WORDS, key=len, reverse=True):
                            idx = t.find(kw)
                            if idx >= 3 and idx + len(kw) == len(t):
                                nxt.extend([t[:idx], kw])
                                split_ok = True
                                break
                            elif idx >= 3 and idx + len(kw) <= len(t) - 3:
                                nxt.extend([t[:idx], kw, t[idx + len(kw) :]])
                                split_ok = True
                                break
                        if not split_ok:
                            nxt.append(t)
                    temp_tokens = nxt
                expanded_words.extend(temp_tokens)
            else:
                expanded_words.append(w)

        formatted_seg = " ".join(expanded_words)
        formatted_seg = " ".join(
            tok.upper() if re.match(r"^[A-Za-z]{1,3}\-\d+[A-Za-z]?$", tok) else tok.title()
            for tok in formatted_seg.split()
        )
        cleaned_segments.append(formatted_seg)

    deduped = []
    seen_low = set()
    for seg in cleaned_segments:
        key_l = re.sub(r"\s+", " ", seg.lower()).strip()
        if key_l not in seen_low:
            seen_low.add(key_l)
            deduped.append(seg)

    return ", ".join(deduped)