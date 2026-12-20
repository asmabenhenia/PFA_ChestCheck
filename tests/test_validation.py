import numpy as np
from PIL import Image

from src.validation import validate_file


def _save(tmp_path, name, arr):
    p = tmp_path / name; Image.fromarray(arr).save(p); return str(p)


def test_valid_gray_image(tmp_path):
    arr = (np.random.default_rng(0).random((300, 300)) * 255).astype(np.uint8)
    img, err, warn = validate_file(_save(tmp_path, "a.png", arr))
    assert img is not None and not err and not warn


def test_errors(tmp_path):
    assert validate_file(None)[1]
    empty = tmp_path / "e.png"; empty.write_bytes(b"")
    assert "empty" in validate_file(str(empty))[1][0]
    bad = tmp_path / "b.png"; bad.write_bytes(b"not an image")
    assert "corrupted" in validate_file(str(bad))[1][0]
    txt = tmp_path / "t.txt"; txt.write_text("x")
    assert "Unsupported" in validate_file(str(txt))[1][0]
    small = _save(tmp_path, "s.png", np.zeros((20, 20), np.uint8))
    assert "too small" in validate_file(small)[1][0]
    big = tmp_path / "big.png"; big.write_bytes(b"0" * 3 * 1024 * 1024)
    assert "too large" in validate_file(str(big), max_mb=2)[1][0]


def test_warnings_for_color_and_uniform(tmp_path):
    rng = np.random.default_rng(1)
    color = (rng.random((200, 200, 3)) * 255).astype(np.uint8)
    assert any("color" in w for w in validate_file(_save(tmp_path, "c.png", color))[2])
    flat = np.full((200, 200), 128, np.uint8)
    assert any("uniform" in w for w in validate_file(_save(tmp_path, "f.png", flat))[2])
