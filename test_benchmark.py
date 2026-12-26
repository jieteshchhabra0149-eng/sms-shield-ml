import unittest
import numpy as np
from benchmark import normalize,group_messages,split_groups,stress,metrics
class BenchmarkTests(unittest.TestCase):
    def test_url_email_digits_normalized(self):
        self.assertEqual(normalize("Hi 123, contact A@b.co!"),normalize("HI 999 contact B@q.io"))
        self.assertEqual(normalize("Go www.example.org!"),normalize("go https://example.net"))
    def test_exact_group(self):
        g,n=group_messages(["Hello 123", "HELLO 456", "Other"])
        self.assertEqual(g[0],g[1]); self.assertNotEqual(g[0],g[2]); self.assertEqual(n,2)
    def test_fuzzy_group(self):
        g,n=group_messages(["A long synthetic sentence using a distinctive arrangement of many words for test purposes.", "A long synthetic sentence using a distinctive arrangement of many words for best purposes.", "Apples"])
        self.assertEqual(g[0],g[1]); self.assertNotEqual(g[0],g[2])
    def test_short_not_fuzzy(self):
        g,_=group_messages(["cat", "car","CAT"])
        self.assertEqual(g[0],g[2]); self.assertNotEqual(g[0],g[1])
    def test_split_group_disjoint_and_repeatable(self):
        g=np.repeat(np.arange(30),2)
        y=np.tile([0,1],30)
        a=split_groups(y,g); b=split_groups(y,g)
        for u,v in zip(a,b): np.testing.assert_array_equal(u,v)
        self.assertEqual(len(set(np.concatenate(a))),60)
        self.assertFalse(set(g[a[0]])&set(g[a[2]]))
        self.assertFalse(set(g[a[0]])&set(g[a[1]]))
        self.assertFalse(set(g[a[1]])&set(g[a[2]]))
    def test_stress(self):
        self.assertEqual(stress("Hi"),"Hi")
        self.assertEqual(stress("alpha beta"),"aplha beta")
        self.assertEqual(len(stress("alpha beta")),len("alpha beta"))
    def test_metrics(self):
        m=metrics(np.array([0,0,1,1]),np.array([0,1,0,1]))
        self.assertEqual([m[k] for k in ("tn","fp","fn","tp")],[1,1,1,1])
        self.assertEqual(m["macro_f1"],.5)
    def test_invalid_archive_rejected(self):
        from benchmark import read_sms
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"foo.zip";p.write_bytes(b"not official")
            with self.assertRaises(ValueError): read_sms(p)
    def test_cli_refuses_existing_output_before_reading_archive(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            frozen=root/"results.json"
            frozen.write_bytes(b"frozen summary")
            proc=subprocess.run([sys.executable,str(Path(__file__).with_name("benchmark.py")),
                                 "--archive",str(root/"missing.zip"),"--out",str(frozen)],
                                 capture_output=True,text=True)
            self.assertEqual(proc.returncode,2)
            self.assertIn("--out already exists",proc.stderr)
            self.assertNotIn("FileNotFoundError",proc.stderr)
            self.assertEqual(frozen.read_bytes(),b"frozen summary")
if __name__=="__main__": unittest.main()
