from src.text_processing import clean_text


def test_clean_text_normalizes_whitespace_and_newlines():
    raw = "  Hello\t\tworld\r\n\r\n\r\nNext   line\x00  "

    assert clean_text(raw) == "Hello world\n\nNext line"


def test_clean_text_handles_empty_input():
    assert clean_text("") == ""

