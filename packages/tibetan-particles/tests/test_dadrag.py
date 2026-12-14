"""Syllables with an invisible second suffix ད (ད་དྲག) accept the particle for ད as well."""
import unittest

from tibetan_particles import fix_particles

BOTH = [("ཀུན", "ཀྱི", "གྱི"), ("དོན", "ཀྱི", "གྱི"), ("རྒྱལ", "ཀྱིས", "གྱིས")]


class DaDrag(unittest.TestCase):
    def test_both_forms_are_left_alone(self):
        for syl, d_form, n_form in BOTH:
            for form in (d_form, n_form):
                text = f"མི་{syl}་{form}་ལམ་ལ་འགྲོ།"
                with self.subTest(text=text):
                    self.assertEqual(fix_particles(text, use_botok=False, groups=["genitive"]), text)

    def test_a_wrong_form_is_still_fixed(self):
        text = "མི་ཀུན་གི་ལམ་ལ་འགྲོ།"
        self.assertEqual(fix_particles(text, use_botok=False, groups=["genitive"]), "མི་ཀུན་གྱི་ལམ་ལ་འགྲོ།")

    def test_an_ordinary_syllable_is_unchanged_by_this(self):
        self.assertEqual(fix_particles("མི་བཟང་ཀྱི་ལམ།", use_botok=False, groups=["genitive"]), "མི་བཟང་གི་ལམ།")


if __name__ == "__main__":
    unittest.main()
