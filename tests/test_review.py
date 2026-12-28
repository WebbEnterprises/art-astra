"""Run from the repository root with python -m unittest tests.test_review -v."""
import unittest
from arms.review import review


def entry(i,d=.02,b=0):
    return dict(index=i,delta=d,b=b,before=0.)


def evaluate(valid, moved=()):
    def check(p):
        ids=tuple(e["index"] for e in p)
        return dict(target_ok=ids in valid,old_out=[5] if ids in moved else [],
                    watch_out=["deliberately ignored"] if 0 in ids else [])
    return check


def same():
    return "parent"


class TestReview(unittest.TestCase):
    def test_greedy_leave_one_can_miss_the_singleton(self):
        check=evaluate({(0,1,2),(1,2),(0,)})
        pool=[entry(i) for i in range(3)]
        greedy=pool[:]
        for item in pool:
            candidate=[e for e in greedy if e!=item]
            if check(candidate)["target_ok"]:
                greedy=candidate
        self.assertEqual(greedy,pool[1:])
        r=review(pool,check,same)
        self.assertEqual(r["patch"],pool[:1])
        self.assertEqual([t["k"] for t in r["trials"]],[0,1,1,1])
        self.assertNotIn("watch_out",str(r))

    def test_rank_exact_cardinality_then_peak_then_norm(self):
        pool=[entry(0,.05),entry(1,.001),entry(2,.04),entry(3,.04),entry(4,.03)]
        r=review(pool,evaluate({(0,1),(2,3),(2,4)}),same)
        self.assertEqual(r["patch"],[pool[2],pool[4]])
        self.assertEqual([t["k"] for t in r["trials"]],[0]+[1]*5+[2]*10)

    def test_protected_loss_triggers_review(self):
        pool=[entry(i) for i in range(3)]
        r=review(pool,evaluate({(0,),(0,1,2)}, {(0,)}),same)
        self.assertEqual(r["k"],3)
        self.assertEqual(r["reviews"][0]["moved"],[5])
        self.assertEqual(r["complete_through"],3)
        self.assertEqual(r["patch"],pool)

    def test_open_is_not_a_partial_success(self):
        pool=[entry(0),entry(1)]
        for r in (review(pool,evaluate(set()),same),
                  review(pool,evaluate({(0,)}),same,max_checks=2),
                  review(pool,evaluate({(0,1)}),same,max_k=1),
                  review(pool,evaluate({(0,)},{(0,)}),same)):
            self.assertEqual(r["status"],"open")
            self.assertIsNone(r["patch"])

    def test_empty_alternatives_and_duplicate_values(self):
        self.assertEqual(review([],evaluate({()}),same)["k"],0)
        r=review([entry(0),entry(0),entry(0,-.01),entry(1)],evaluate({(0,1)}),same)
        self.assertEqual(r["patch"],[entry(0,-.01),entry(1)])
        self.assertEqual(len(r["trials"]),6)

    def test_stale_parent_and_incomplete_result(self):
        state=[1]
        def bad(p):
            state[0]+=1
            return dict(target_ok=True,old_out=[])
        with self.assertRaises(RuntimeError):
            review([],bad,lambda:state[0])
        with self.assertRaises(ValueError):
            review([],lambda p:dict(target_ok=True,old_out=None),same)
        with self.assertRaises(ValueError):
            review([entry(0),dict(entry(0,.03),before=.1)],evaluate(set()),same)


if __name__=="__main__":
    unittest.main()
