"""Same shape alone cannot establish that two probability arrays line up."""
from pathlib import Path
import sys
import numpy as np
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
from v024_archive import ARRAYS, aligned


def example():
    ids = np.array(["A", "B", "C"])
    meta = {"ids_"+k: ids for k in ARRAYS}
    meta.update(classes=np.array(["fish","transit"]), fold_id=np.array([0, 1, 0]))
    p = np.array([[.1,.9],[.5,.5],[.8,.2]])
    return meta, {k:p for k in ARRAYS}


class ArchiveTests(unittest.TestCase):
    def test_reordered_ids_classes_and_folds(self):
        meta, p = example()
        perm = [2,0,1]
        archive = {"ids_"+k: meta["ids_"+k][perm] for k in ARRAYS}
        archive.update(classes=meta["classes"][::-1], fold_id=meta["fold_id"][perm])
        archive.update({k:v[perm,::-1] for k,v in p.items()})
        for k,v in aligned(archive,meta).items():
            np.testing.assert_array_equal(v,p[k])



    def test_invalid_archives(self):
        meta,p=example()
        for key,value in [
            ("ids_probs_late", np.array(["A","B","D"])),
            ("ids_probs_north", np.array(["A","A","C"])),
            ("fold_id", np.array([1,0,1])),
            ("classes", np.array(["fish","cargo"])),
            ("test_probs", np.full((3,2),np.nan)),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                aligned({**meta,**p,key:value}, meta)


if __name__ == "__main__":
    unittest.main()
