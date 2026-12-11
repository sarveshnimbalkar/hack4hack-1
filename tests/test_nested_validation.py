import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
from nested_validation import outer_reserved_ids,guarded_partition,validate_selection_ids

class NestedValidationTests(unittest.TestCase):
    def test_reservation_closes_both_holdouts_over_groups(self):
        roles=pd.DataFrame({'encounter_group':[1,1,2,3], 'geographic':['validation','purged','train','train'], 'temporal':['train','train','validation','train']},index=list('abcd'))
        self.assertEqual(set(outer_reserved_ids(roles)),set('abc'))
    def test_development_excludes_outer_from_training_and_calibration(self):
        roles=pd.DataFrame({'encounter_group':range(5),'geographic':['train','train','validation','validation','purged']},index=list('abcde'))
        tr,va=guarded_partition(roles,'geographic',pd.Index(['a','c']),True)
        self.assertEqual(list(tr),['b']);self.assertEqual(list(va),['d'])
    def test_group_leak_rejected_even_with_distinct_ships(self):
        roles=pd.DataFrame({'encounter_group':[1,1],'geographic':['train','validation']},index=['a','b'])
        with self.assertRaisesRegex(ValueError,'group'):guarded_partition(roles,'geographic',pd.Index([]),True)
    def test_outer_training_may_use_other_outer_fold_but_not_own(self):
        roles=pd.DataFrame({'encounter_group':[1,2,3],'geographic':['train','train','validation']},index=list('abc'))
        tr,va=guarded_partition(roles,'geographic',pd.Index(['b','c']),False)
        self.assertEqual(list(tr),['a','b']);self.assertEqual(list(va),['c'])
    def test_contaminated_selection_manifest_rejected(self):
        with self.assertRaisesRegex(ValueError,'provenance'):validate_selection_ids({'dev':['a','x']},['x'])
    def test_duplicate_ids_rejected(self):
        roles=pd.DataFrame({'encounter_group':[1,2],'geographic':['train','validation']},index=['a','a'])
        with self.assertRaisesRegex(ValueError,'Duplicate'):guarded_partition(roles,'geographic',[],True)

if __name__=='__main__':unittest.main()
