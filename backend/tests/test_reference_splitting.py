"""Reference lists are split into single entries in the layouts that real PDFs produce."""

from __future__ import annotations

import pytest
from paper_core.references import extract_reference_candidates

APA_WITH_NUMBERS_AT_LINE_STARTS = """
Boyd, S., & Vandenberghe, L.
2004. Convex optimization in practice. Cambridge University Press.
Abele, A., & Fiske, S. (2021). Navigating the social world together. Psychological Review,
128. https://doi.org/10.1037/rev0000262
Alves, H. (2018). Sharing rare attitudes attracts people. Personality Bulletin, 44(8),
1270. https://doi.org/10.1177/0146167218766861
"""

FULL_NAMES_WITH_CITING_PAGES = """
Daniil A Boiko, Robert MacKnight, and Gabe Gomes. Autonomous chemical research with
large language models. Nature, 624(7992):570-578, 2023. 1, 4
Yupeng Chang, Xu Wang, and Yuan Wu. A survey on evaluation of large language models.
ACM Transactions on Intelligent Systems, 15(3):1-45, 2024. 2
Omar Khattab and Matei Zaharia. Reflective prompt evolution can outperform learning, 2025.
"""

SURNAME_INITIALS = """
Abe O, Masutani Y, Aoki S (2004) Topography of the human corpus callosum. J Comput Assist
28:533-539. CrossRef Medline
Avants BB, Epstein CL, Gee JC (2008) Symmetric diffeomorphic image registration. Med Image
Anal 12:26-41. CrossRef Medline
Binder JR, Desai RH (2011) The neurobiology of semantic memory. Trends Cogn Sci 15:527-536.
"""

NUMBER_ON_ITS_OWN_LINE = """
1.
Almeida, L. S., & Jakobs, C. (2006). Creatine synthesis in brain cells. Neurochemistry, 97.
2.
Avgerinos, K. I., & Spyrou, N. (2018). Effects of creatine on cognition. Gerontology, 108.
3.
Balestrino, M. (2021). Role of creatine in the heart and brain. Nutrients, 13(4), 1215.
"""

LABELS = """
[ACB17]
Martin Arjovsky and Soumith Chintala. Wasserstein generative adversarial networks, 2017.
[BDHM+17] Shai Ben-David and Pavel Hrubes. A learning problem independent of set theory, 2017.
[BH89]
Pierre Baldi and Kurt Hornik. Neural networks and principal component analysis, 1989.
"""


@pytest.mark.parametrize(
    "entries",
    [
        APA_WITH_NUMBERS_AT_LINE_STARTS,
        FULL_NAMES_WITH_CITING_PAGES,
        SURNAME_INITIALS,
        NUMBER_ON_ITS_OWN_LINE,
        LABELS,
    ],
)
def test_each_reference_is_one_candidate(entries: str) -> None:
    assert extract_reference_candidates(f"Body text.\n\nReferences\n{entries}").total_detected == 3


def test_initials_before_surnames_start_new_entries() -> None:
    section = """# Paper

## References

D. Amodei, S. Ananthanarayanan, R. Anubhai, J. Bai, E. Battenberg, C. Case, J. Casper, Q. Cheng,
G. Chen, et al. Deep speech 2: End-to-end speech recognition in English. In ICML, 2016.
P. Bartlett, D. J. Foster, and M. Telgarsky. Spectrally-normalized margin bounds for networks. NIPS,
2017.
A. van den Oord, Y. Li, and O. Vinyals. Representation learning with predictive coding. 2018.
S. Zagoruyko and N. Komodakis. Wide residual networks for image tasks. BMVC, 2016.
"""
    assert [c.title for c in extract_reference_candidates(section).candidates] == [
        "Deep speech 2: End-to-end speech recognition in English",
        "Spectrally-normalized margin bounds for networks",
        "Representation learning with predictive coding",
        "Wide residual networks for image tasks",
    ]
