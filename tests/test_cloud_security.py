import unittest
from cloud.security import new_token,digest,password_hash,verify_password
from cloud.plans import PLANS
class SecurityTests(unittest.TestCase):
    def test_password(self):
        p="a local test password"
        h=password_hash(p)
        self.assertTrue(verify_password(p,h))
        self.assertFalse(verify_password("wrong",h))
        self.assertNotEqual(h,password_hash(p))
    def test_token(self):
        a,b=new_token("tvk"),new_token("tvk")
        self.assertNotEqual(a,b)
        self.assertEqual(len(digest(a)),64)
        self.assertGreater(PLANS["pro"]["characters"],PLANS["free"]["characters"])
