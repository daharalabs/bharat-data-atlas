from bda.audit.pii import pii_hits, verhoeff_valid

# Verhoeff's tables, written out here so the test number does not come from the code under test
D = [[int(c) for c in row] for row in (
    "0123456789", "1234067895", "2340178956", "3401289567", "4012395678",
    "5987604321", "6598710432", "7659821043", "8765932104", "9876543210",
)]
P = [[int(c) for c in row] for row in (
    "0123456789", "1576283094", "5803796142", "8916043527", "9453126870",
    "4286573901", "2793806415", "7046913258",
)]


def with_check_digit(body: str) -> str:
    for digit in "0123456789":
        number, checksum = body + digit, 0
        for i, ch in enumerate(reversed(number)):
            checksum = D[checksum][P[i % 8][int(ch)]]
        if checksum == 0:
            return number
    raise AssertionError("no check digit")


def test_verhoeff_accepts_a_generated_number_and_rejects_one_changed_digit():
    number = with_check_digit("23456789012")
    assert verhoeff_valid(number)
    changed = number[:4] + str((int(number[4]) + 1) % 10) + number[5:]
    assert not verhoeff_valid(changed)


def test_aadhaar_hits_plain_and_grouped_but_not_inside_longer_numbers():
    number = with_check_digit("23456789012")
    grouped = f"{number[:4]} {number[4:8]} {number[8:]}"
    assert pii_hits(f"id {number}.")["aadhaar"] == 1
    assert pii_hits(f"id {grouped}.")["aadhaar"] == 1
    assert pii_hits(f"id {number}7")["aadhaar"] == 0
    assert pii_hits(f"card 1111 {grouped}")["aadhaar"] == 0
    wrong = number[:-1] + str((int(number[-1]) + 1) % 10)
    assert pii_hits(wrong)["aadhaar"] == 0


def test_pan_mobile_email():
    hits = pii_hits("PAN ABCDE1234F, call +91 9876543210 or 8765432109, write a.b+c@example.co.in.")
    assert hits == {"aadhaar": 0, "pan": 1, "mobile": 2, "email": 1}


def test_no_false_hits_on_near_misses():
    assert pii_hits("abcde1234f XABCDE1234F 1234567890 98765432100 a@b @example.com") == {
        "aadhaar": 0, "pan": 0, "mobile": 0, "email": 0
    }


def test_aadhaar_never_starts_with_0_or_1():
    assert pii_hits(with_check_digit("12345678901"))["aadhaar"] == 0
    assert pii_hits(with_check_digit("02345678901"))["aadhaar"] == 0
    assert pii_hits(with_check_digit("92345678901"))["aadhaar"] == 1
