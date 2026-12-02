import bz2
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    from data.diverse_vi_sources import passages, supplement
except ModuleNotFoundError as exc:
    if exc.name not in {"mwparserfromhell", "pyarrow", "pyarrow.parquet"}:
        raise
    raise unittest.SkipTest(
        "Source extraction dependencies missing; run python -m pip install -r requirements-data.txt"
    ) from exc


class DiverseSourcesTest(unittest.TestCase):
    def test_omit_malformed_paragraph_without_splicing_its_neighbors(self):
        first = ("Người dân trong làng dành buổi sáng để cùng nhau chăm sóc ruộng lúa và những vườn cây ăn quả. " * 3).strip()
        last = ("Những người thợ đã trở lại trường học để hoàn thành chiếc bàn cho thư viện vào buổi chiều hôm ấy. " * 3).strip()
        text = "\n".join((first, "==thẻ chưa hiểu==", last, "Tham khảo", first))
        self.assertEqual(list(passages(text)), [first,last])

    def test_sentence_attribution_and_language(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/"sentences.bz2"
            records=[
                "1\tvie\tChúng ta cùng đi ăn tối nhé?\tLan\tdate\tdate",
                "2\tvie\tChúng ta cùng đi ăn tối nhé?\t\\N\tdate\tdate",
                "3\teng\tChúng ta cùng đi ăn tối nhé?\tLan\tdate\tdate",
            ]
            path.write_bytes(bz2.compress("\n".join(records).encode()))
            result=list(supplement("tatoeba",path))
            self.assertEqual([r["id"] for r in result],["tatoeba-1"])
            self.assertEqual(result[0]["author"],"Lan")
