import bz2
import xml.etree.ElementTree as ET

from predictor import split_words

SOURCE = "webbnyheter2013.xml.bz2"
OUTPUT = "corpus.txt"

kept = 0
skipped = 0

with bz2.open(SOURCE) as source, open(OUTPUT, "w", encoding="utf-8") as out:
    for _, elem in ET.iterparse(source):
        if elem.tag == "sentence":
            tokens = [token.text for token in elem if token.text]
            words = split_words(" ".join(tokens))

            # 5 words in and 1 word out, so at least 6 are needed
            if len(words) >= 6:
                out.write(" ".join(words) + "\n")
                kept += 1
            else:
                skipped += 1

            elem.clear()
        elif elem.tag == "text":
            elem.clear()

print(f"Kept {kept:,} sentences, skipped {skipped:,} short ones")
print(f"Saved to {OUTPUT}")
