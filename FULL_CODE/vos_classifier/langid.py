"""Heuristic language-variety detector for Latin-script Indian retail feedback.

There is no language column in the data, so we detect one of:
    en (English), hi (Hinglish), ta (transliterated Tamil), mr (transliterated Marathi)
by counting distinctive function words / morphemes. Hindi and Marathi share many
words (nahi, kay, paise ...), so shared tokens are not counted for either.
English homographs ("the", "to", "me", "par", "hi") are excluded on purpose.

This is a *heuristic*; its accuracy is audited by hand (results/langid_audit.csv) and
per-language metrics are therefore reported as "heuristic-language" slices.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z]+")

HI = set(["hai", "hain", "tha", "thi", "nahin", "nhi", "mein", "mujhe", "mera", "meri", "mere", "hum", "humko", "aapka", "aapki", "aapke", "aapko", "aapse", "kya", "kyu", "kyun", "kab", "kaise", "kaun", "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "karo", "karke", "kiya", "kiye", "ki", "ka", "ko", "se", "bhi", "wala", "wali", "wale", "diya", "diye", "dena", "liya", "lena", "koi", "kuch", "bahut", "bohot", "bahot", "accha", "acha", "achha", "bilkul", "yaar", "bhai", "bhaiya", "abhi", "phir", "jab", "tab", "sab", "milta", "mila", "mili", "kal", "aaj", "hoga", "hogi", "chahiye", "pe", "aur", "lekin", "magar", "sirf", "waqt", "khatam", "pighal", "gande", "ganda", "dukaan", "samaan", "saman", "wapas", "karna", "karni", "hua", "hui", "hue", "hoon", "hun", "yeh", "woh", "maine", "liye", "bataiye", "dijiye", "bata", "baat", "theek", "boliye", "sahayata", "madad", "dhanyavaad", "shukriya", "aayega", "aaya", "kabhi", "ghante", "pichle", "hamesha", "bura", "sohna", "karegi", "asuvidha", "maafi", "batane", "ummeed", "khush", "baaki", "sakta", "sakte", "sakti", "tak", "hafte", "dhyaan", "barbaad", "jagah", "baje", "yahan", "kisi", "subah", "har", "galat", "padta", "shaam", "durust", "saalon", "behtar", "dekh", "cheez", "doosri", "doosra", "lijiye", "pehle", "lega", "badi", "samajh", "sunke", "likhna", "likh", "lage", "aadha", "ghanta", "dono", "lambi", "zyada", "jaake", "andar", "intezaar", "bataya", "poora", "mangta", "unka", "unki", "hamara", "hamari", "humne", "naya", "nayi", "purana", "bekaar", "sudhaar", "kijiye", "karenge", "karunga", "raat", "din", "jo", "log", "aise", "toh", "jaldi"])

TA = set(["illa", "illai", "irukku", "iruku", "irundhu", "irundhadhu", "irundhuchu", "romba", "rombha", "enna", "enaku", "enakku", "naan", "neenga", "unga", "ungal", "ungalukku", "ungala", "avanga", "vandhu", "vandha", "vandhuchu", "aachu", "aagudhu", "agudhu", "pochu", "ponga", "podunga", "kudunga", "sollunga", "theriyala", "paathen", "paarthen", "kidaikala", "kidaikkala", "venum", "vendam", "adhigam", "konjam", "ellam", "inga", "anga", "epdi", "eppadi", "thaan", "dhaan", "kooda", "mattum", "sapadu", "kadai", "kadaila", "kaasu", "panam", "thirumba", "oru", "rendu", "moonu", "naal", "nalaikku", "nethu", "inniki", "innaiku", "iruntha", "irundha", "nalla", "mosam", "mosamaana", "azhugi", "azhugudhu", "pannunga", "panna", "pannala", "pannanga", "varala", "varudhu", "vechu", "vachu", "thappa", "thappana", "porul", "kitta", "kittae", "vanakkam", "nadandhadhu", "idhu", "idha", "indha", "endha", "nandri", "dhadava", "pesuren", "varaverkiren", "mudiyum", "aana", "eppovum", "emaatram", "chinna", "periya", "vishayam", "vera", "aagala", "panninom", "pannitten", "pannuvaanga", "mannikkavum", "sirammathukku", "sambandhapatta", "anuppitten", "sonnadhukku", "nerathula", "innum", "vendiyadhaa", "vaaya", "varum", "varave", "saayangalam", "kaalaila", "yaarum", "pottirukku", "thedinen", "engayum", "maatten", "ponom", "munnaadi", "poga", "vaangina", "vaanginen", "kedaikala", "paarunga", "sonnaanga", "pottaanga", "edukkadha", "nadakkudhu", "thirupthi", "mela", "neramum", "kavanam", "ulla", "kettu", "pona", "maadhiri", "prachanai", "apram"])

MR = set(["aahe", "ahe", "aahet", "ahet", "zala", "zali", "zale", "jhala", "jhali", "ani", "aani", "kaay", "mala", "amhi", "tumhi", "tumcha", "tumchi", "tumchya", "tumche", "tumchyashi", "aapla", "aapli", "aaple", "kasa", "kashi", "kase", "milat", "milala", "milali", "sampla", "sampli", "sampale", "samplay", "khup", "khoop", "ithe", "ithla", "tithe", "kadhi", "aata", "nako", "pahije", "pahijet", "karun", "kela", "keli", "kele", "dila", "dili", "dile", "ghetla", "ghetli", "bagha", "baghitla", "sanga", "sangu", "shakal", "shakte", "shakto", "ahat", "hoto", "hotat", "yeil", "jaat", "vatla", "vatle", "madhe", "madhye", "madhun", "madhli", "cha", "chi", "che", "chya", "kiti", "thoda", "jast", "sagla", "sagle", "ekda", "punha", "parat", "bola", "bolto", "bolte", "swagat", "nirasha", "vait", "gairsoyi", "karel", "kara", "fakt", "goshta", "ghadla", "kahich", "kahi", "laksha", "kadhich", "ajun", "aala", "aali", "sangitlya", "sangitli", "pathavla", "konti", "kshama", "tasaat", "sampark", "apeksha", "nehmi", "maglya", "majha", "karu", "nantar", "divsanpurvi", "ushira", "navhti", "taji", "kade", "kityek", "varshanpasun", "phal", "mhanala", "mhanale", "lihillay", "lavlach", "lagla", "gheun", "vishay", "sangtoy", "yenar", "sadle", "ghetlelya", "paiki", "ardhe", "aatun", "parva", "sandhyakalchya", "gardit", "padlei", "zalay", "udalay", "bojvara", "kharach", "chhan", "farshi", "pasara", "sngitla", "ssngitla", "ashi", "dusrikade", "vicharta", "jodle", "dusryanda", "purna", "aikun", "vistarane", "potala"])

_TA_SUFFIX = ("nga", "dhu", "chu", "kku", "inen", "aanga")
_MR_SUFFIX = ("lela", "leli", "aycha", "aychi", "pasun")


def score_language(text: str) -> dict:
    toks = _TOKEN.findall(str(text).lower())
    hi = sum(t in HI for t in toks)
    ta = sum(t in TA for t in toks) + sum(1 for t in toks if len(t) > 4 and t not in TA and t.endswith(_TA_SUFFIX))
    mr = sum(t in MR for t in toks) + sum(1 for t in toks if len(t) > 4 and t not in MR and t.endswith(_MR_SUFFIX))
    return {"hi": hi, "ta": ta, "mr": mr, "n": len(toks)}


def detect_language(text: str) -> str:
    s = score_language(text)
    ranked = sorted((("hi", s["hi"]), ("ta", s["ta"]), ("mr", s["mr"])), key=lambda kv: -kv[1])
    best, top = ranked[0]
    if top == 0:
        return "en"
    if top == ranked[1][1]:
        tied = {k for k, v in ranked if v == top}
        for k in ("ta", "mr", "hi"):          # Tamil / Marathi markers are more distinctive than Hindi ones
            if k in tied:
                return k
    return best
