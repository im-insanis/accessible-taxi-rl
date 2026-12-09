"""Print encoding and the first lines of each raw CSV."""
import sys

for f in sys.argv[1:]:
    b = open(f, "rb").read(4000)
    b = b[: b.rfind(b"\n")]  # avoid cutting a multibyte character
    for enc in ("utf-8-sig", "cp949"):
        try:
            t = b.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    print("=====", f, "enc=", enc)
    print("\n".join(t.splitlines()[:6]))
