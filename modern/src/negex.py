"""Multilingual rule-based report labeller (NegEx-style) for the 12 knee findings.

Languages: en, es, tr, hr/bs, el, de, bg, nl, fr. All text is normalised first (lower case, accents removed,
special letters mapped), so every pattern below is written WITHOUT accents.

Per finding and report the output is one evidence state, the same schema as the LLM labeller:
  present / uncertain / absent / not_mentioned
Mechanics (Chapman et al. 2001 style):
  - sentences are split on . ; ! ? and new lines
  - "concept" findings (effusion, synovitis, Baker's, contusion, fracture): each term hit is classified by
    hedge / negation triggers in a window before (pre) and after (post) the term
  - "structure" findings (ACL, MCL, menisci): lesion and normality cues are attached to the NEAREST structure
    mention in the sentence (PCL / LCL / generic structures act as distractors)
  - OA: OA cues are attached to the nearest side word (medial / lateral / patellofemoral);
    "tricompartmental" marks all three
  - report level: present if any affirmed mention, else uncertain, else absent, else not_mentioned
"""
import re
import unicodedata

# ----------------------------------------------------------------------------- normalisation
_MAP = str.maketrans({"ı": "i", "đ": "d", "ß": "ss", "µ": "μ", "ς": "σ", "œ": "oe", "æ": "ae", "ø": "o"})


def normalise(text):
    t = unicodedata.normalize("NFD", str(text))
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    return t.lower().translate(_MAP)


def sentences(text):
    return [s for s in re.split(r"[.;!?\n]+|\s-\s|\s>\s|\*", text) if s.strip()]


_B = r"(?![a-zα-ωа-я0-9])"


def rx(words):
    """Compile alternatives; each starts at a word boundary and, unless it ends in a \\w* wildcard,
    also ends at one (so short abbreviations like 'acl', 'dis', 'pf' do not match inside longer words)."""
    words = [normalise(w) for w in words]
    alts = [w if w.endswith((r"\w*", r"\w+")) else f"(?:{w}){_B}" for w in words]
    return re.compile(r"(?<![a-zα-ωа-я0-9])(?:" + "|".join(alts) + ")")


_TERMINATOR = re.compile(r",|:|\bbut\b|\bhowever\b|\bpero\b|\baber\b|\bjedoch\b|\bama\b|\bancak\b|\bmais\b|"
                         r"\bmaar\b|\bali\b|\bαλλα\b|\bно\b|\bwhereas\b|\bwhile\b")


# ----------------------------------------------------------------------------- triggers
NEG_PRE = rx([
    r"no", r"not", r"without", r"negative for", r"absence of", r"free of", r"neither", r"nor",
    r"sin", r"ausencia de", r"no se (observa|identifica|aprecia|visualiza|evidencia)\w*", r"no hay", r"descarta",
    r"kein\w*", r"ohne", r"nicht", r"kein nachweis", r"ausschluss",
    r"geen", r"zonder", r"niet",
    r"pas de", r"pas d", r"sans", r"aucun\w*", r"absence d\w*",
    r"bez", r"nema", r"ne (nalazi|prati|vidi|uocava)\w*", r"nije",
    r"δεν", r"χωρισ", r"ουδεν", r"απουσια",
    r"без", r"няма", r"не се", r"липсва\w*", r"не",
    r"herhangi bir",
])
NEG_POST = rx([
    r"not (seen|identified|detected|demonstrated|present|visualized|visualised)", r"is absent", r"are absent",
    r"none", r"negative",
    r"izlenmedi", r"izlenmemis\w*", r"saptanmadi", r"saptanmamis\w*", r"gorulmedi", r"yok", r"izlenmemektedir",
    r"rastlanmadi", r"mevcut degil", r"bulunmamaktadir", r"secilmedi",
    r"ausgeschlossen", r"nicht (nachweisbar|abgrenzbar|erkennbar)",
    r"aucune?", r"absente?s?",
    r"ne (nalazi|prati|vidi)\w*", r"nema",
    r"не се (визуализира|установява|откри)\w*", r"липсва",
    r"no (se )?(observa|identifica)\w*", r"descartad\w*",
    r"δεν (παρατηρ|αναγνωρ|απεικον)\w*",
])
HEDGE = rx([
    r"possible", r"possibly", r"probabl\w*", r"suspect\w*", r"suspicio\w*", r"likely", r"may (be|represent)",
    r"cannot be excluded", r"can not be excluded", r"not excluded", r"r/o", r"rule out", r"questionabl\w*",
    r"equivocal", r"in favou?r of", r"suggest\w*", r"could (be|represent)", r"differential",
    r"posibl\w*", r"probabl\w*", r"sospech\w*", r"sugier\w*", r"sugestiv\w*", r"podria\w*", r"no se descarta\w*",
    r"olasi\w*", r"muhtemel\w*", r"suphe\w*", r"dusundur\w*", r"ekarte edilemedi",
    r"fraglich\w*", r"verdacht\w*", r"v\.a", r"moglich\w*", r"wahrscheinlich\w*", r"dd",
    r"mogelijk\w*", r"waarschijnlijk\w*", r"verdenking\w*", r"verdacht\w*",
    r"possibl\w*", r"evoqu\w*", r"pouvant", r"suspicion\w*",
    r"moguc\w*", r"vjerojatn\w*", r"suspekt\w*", r"sumnj\w*", r"najvjerojatnije",
    r"πιθαν\w*", r"υποψ\w*", r"ενδεχομεν\w*",
    r"вероятн\w*", r"възможн\w*", r"съмнени\w*", r"суспект\w*",
])
PRE_WINDOW, POST_WINDOW = 45, 35   # characters

# ----------------------------------------------------------------------------- concept findings
CONCEPTS = {
    "Effusion": [r"effusion", r"ha?emarthros\w*", r"derrame", r"hemartros\w*", r"efuzyon\w*", r"sivi artis\w*",
                 r"eklem (ici )?sivi\w*", r"\w*erguss\w*", r"hydrops", r"gewrichtsvocht", r"effusie",
                 r"epanchement", r"hemarthrose", r"izljev\w*", r"hemartroz\w*", r"συλλογ\w* υγρου", r"υγρου",
                 r"υδαρθρ\w*", r"αιμαρθρ\w*", r"излив\w*", r"хемартроз\w*", r"течност"],
    "Synovitis": [r"synovitis", r"synovial (thickening|hypertroph\w*|prolifera\w*)", r"sinovitis",
                  r"engrosamiento sinovial", r"sinovit\w*", r"sinovyal kalinlas\w*", r"synovialitis",
                  r"\w*synovialitis", r"synoviale verdikking", r"synovite", r"sinovij\w* (proliferac|zadeblj)\w*",
                  r"(proliferac|zadeblj)\w* sinovij\w*", r"υμενιτ\w*", r"αρθρικ\w* υμεν\w*", r"синовит\w*",
                  r"синовиал\w* (удебел|пролифер)\w*", r"thickened synovi\w*"],
    "Baker's": [r"baker\w*", r"бейкер\w*", r"киста в поплитеалн\w* ямка", r"поплитеалн\w* киста", r"κυστη baker\w*", r"popliteal cyst", r"quiste poplite\w*", r"popliteal kist\w*",
                r"poplitea(le)? cyste", r"kyste poplite\w*", r"poplitealn\w* cist\w*", r"ιγνυακ\w* κυστ\w*",
                r"бейкер\w*", r"поплитеал\w* киста"],
    "Contusion": [r"contusion\w*", r"bone bruis\w*", r"(bone )?marrow o?edema", r"bone o?edema", r"contusion",
                  r"contusion osea", r"contusiones oseas", r"edema oseo", r"edema de (la )?medula osea",
                  r"kontuzyon\w*", r"kemik iligi odem\w*", r"kemik ici odem\w*", r"kemikte .{0,20}odem",
                  r"knochenmarks?odem\w*", r"knochenodem\w*", r"kontusion\w*", r"botoedeem", r"beenmergoedeem",
                  r"kneuzing\w*", r"contusie", r"oedeme (osseux|de la moelle\w*|medullaire)", r"contusion osseuse",
                  r"kontuzij\w*", r"kostan\w* edem\w*", r"edem\w* kost\w*", r"edem\w* (kostane )?srzi",
                  r"μωλωπ\w*", r"θλασ\w*", r"οιδημα\w* (του )?(οστικου )?μυελου", r"οστεομυελικ\w* οιδημ\w*",
                  r"оток на костния мозък", r"контуз\w*", r"костно-?мозъчен едем", r"костномозъчен едем",
                  r"костен едем"],
    "Fracture": [r"fractur\w*", r"impaction", r"avulsion", r"segond", r"fractura\w*", r"fraktur\w*",
                 r"kirik\w*", r"(subchondrale |knocherne\w* )?impression\w*", r"\w*ausriss\w*", r"fractuur",
                 r"breuk\w*", r"avulsie", r"fracture\w*", r"arrachement", r"prijelom\w*", r"impresij\w*",
                 r"καταγμ\w*", r"αποσπαστικ\w*", r"фрактур\w*", r"счупван\w*"],
}

# ----------------------------------------------------------------------------- structure findings
STRUCT = {  # label or distractor -> patterns
    "ACL": [r"acl", r"ocb", r"on capraz\w*", r"πχσ", r"anterior cruciate", r"lca", r"ligamento cruzado anterior", r"cruzado anterior",
            r"on capraz\w*", r"vkb", r"vorder\w* kreuzband\w*", r"voorste kruisband", r"ligament croise anterieur",
            r"croise anterieur", r"prednj\w* kriz\w*", r"πρoσθι\w* χιαστ\w*", r"προσθι\w* χιαστ\w*",
            r"предн\w* кръстн\w*", r"lka", r"lca"],
    "PCL": [r"pcl", r"posterior cruciate", r"lcp", r"cruzado posterior", r"arka capraz\w*", r"hkb",
            r"hinter\w* kreuzband\w*", r"achterste kruisband", r"akb", r"croise posterieur", r"straznj\w* kriz\w*",
            r"οπισθι\w* χιαστ\w*", r"задн\w* кръстн\w*"],
    "CRUCIATES": [r"cruciates", r"cruzados", r"capraz\w*", r"χιαστοι", r"χιαστων", r"krizni ligamenti", r"kreuzbander", r"cruciate ligaments", r"ligamentos cruzados", r"capraz bag\w*",
                  r"kreuzbander", r"kruisbanden", r"ligaments croises", r"kriz\w* ligament\w*", r"χιαστ\w* συνδεσμ\w*",
                  r"кръстн\w* връзки"],
    "MCL": [r"mcl", r"mediaal collater\w*", r"mediale collater\w*", r"lci", r"colateral interno", r"ligamento lateral interno", r"medial collateral", r"tibial collateral", r"lcm", r"lli", r"colateral medial",
            r"lateral interno", r"medial kollateral\w*", r"ic yan bag\w*", r"innenband\w*",
            r"medial\w* kollateralband\w*", r"mediale collateral\w*", r"mediale band", r"collateral medial",
            r"lateral interne", r"medijaln\w* kolateral\w*", r"unutarnj\w* kolateral\w*", r"εσω πλαγι\w*",
            r"медиал\w* колатерал\w*", r"вътрешн\w* колатерал\w*"],
    "LCL": [r"lcl", r"fcl", r"lateral collateral", r"fibular collateral", r"lle", r"colateral lateral",
            r"lateral externo", r"lateral kollateral\w*", r"dis yan bag\w*", r"aussenband\w*",
            r"lateral\w* kollateralband\w*", r"laterale collateral\w*", r"collateral lateral", r"lateral externe",
            r"lateraln\w* kolateral\w*", r"vanjsk\w* kolateral\w*", r"εξω πλαγι\w*", r"латерал\w* колатерал\w*"],
    "COLLATERALS": [r"collateral ligaments", r"colaterales", r"yan bag\w*", r"πλαγιοι", r"πλαγιων", r"kolateralni ligamenti", r"kollateralbander", r"collaterale banden", r"ligamentos colaterales", r"kollateral bag\w*", r"kollateralband\w*",
                    r"collaterale banden", r"ligaments collateraux", r"kolateral\w* ligament\w*",
                    r"πλαγι\w* συνδεσμ\w*", r"колатерал\w* лигамент\w*", r"колатерал\w* връзки"],
    "Medial Meniscus": [r"medial menisc\w*", r"menisco (medial|interno)", r"medial menisk\w*", r"ic menisk\w*",
                        r"innenmenisk\w*", r"im[- ]?(hinterhorn|vorderhorn|hh|vh|corpus|pars)\w*", r"medial\w* menisk\w*", r"mediale menisc\w*", r"binnenmenisc\w*",
                        r"menisque (interne|medial)", r"medijaln\w* menisk\w*", r"unutarnj\w* menisk\w*",
                        r"εσω μηνισκ\w*", r"μηνισκ\w* εσω", r"медиал\w* менискус\w*", r"вътрешн\w* менискус\w*",
                        r"meniscus medialis"],
    "Lateral Meniscus": [r"lateral menisc\w*", r"menisco (lateral|externo)", r"lateral menisk\w*", r"dis menisk\w*",
                         r"aussenmenisk\w*", r"am[- ]?(hinterhorn|vorderhorn|hh|vh|corpus|pars)\w*", r"lateral\w* menisk\w*", r"laterale menisc\w*",
                         r"buitenmenisc\w*", r"menisque (externe|lateral)", r"lateraln\w* menisk\w*",
                         r"vanjsk\w* menisk\w*", r"εξω μηνισκ\w*", r"μηνισκ\w* εξω", r"латерал\w* менискус\w*",
                         r"външн\w* менискус\w*", r"meniscus lateralis"],
    "MENISCI": [r"menisci", r"meniscus", r"meniscos", r"menisku[sl]\w*", r"menisken", r"menisci", r"menisques",
                r"menisk\w*", r"μηνισκ\w*", r"менискус\w*", r"menisc\w*"],
    "BOTH_MENISCI": [r"menisco (interno|medial) y (lateral|externo)", r"menisco (lateral|externo) y (interno|medial)",
                     r"medial and lateral menisc\w*", r"lateral and medial menisc\w*", r"both menisc\w*",
                     r"ambos meniscos", r"medial ve lateral menisk\w*", r"her iki menisk\w*", r"beide\w* menisk\w*",
                     r"innen- und aussenmenisk\w*", r"beide menisci", r"mediale en laterale menisc\w*",
                     r"menisques (interne et externe|medial et lateral)", r"deux menisques",
                     r"medijaln\w* i lateraln\w* menisk\w*", r"oba menisk\w*", r"εσω και εξω μηνισκ\w*",
                     r"αμφοτερ\w* μηνισκ\w*", r"двата менискус\w*", r"медиалн\w* и латералн\w* менискус\w*"],
}
FAMILY = {  # which structures compete for a cue; generic structures map to their members
    "ligament": ["ACL", "PCL", "CRUCIATES", "MCL", "LCL", "COLLATERALS"],
    "meniscus": ["Medial Meniscus", "Lateral Meniscus", "MENISCI", "BOTH_MENISCI"],
}
GENERIC = {"CRUCIATES": ["ACL"], "COLLATERALS": ["MCL"], "MENISCI": ["Medial Meniscus", "Lateral Meniscus"],
           "BOTH_MENISCI": ["Medial Meniscus", "Lateral Meniscus"]}
LESION = {
    "ligament": [r"tear\w*", r"torn", r"ruptur\w*", r"disrupt\w*", r"discontinu\w*", r"sprain\w*", r"injur\w*",
                 r"rotura\w*", r"desgarr\w*", r"esguince", r"lesion\w*", r"yirtik\w*", r"rupt\w*", r"hasar\w*",
                 r"kopu\w*", r"riss\w*", r"einriss\w*", r"lasion\w*", r"zerrung\w*", r"distorsion\w*", r"scheur\w*",
                 r"ruptuur", r"laesie", r"distorsie", r"dechirure\w*", r"entorse\w*", r"puknuc\w*", r"lezij\w*",
                 r"istegnuc\w*", r"ρηξ\w*", r"κακωσ\w*", r"διαστρεμμ\w*", r"руптур\w*", r"разкъсван\w*", r"лезия",
                 r"травм\w*", r"partial\w*", r"parcial\w*"],
    "meniscus": [r"tear\w*", r"torn", r"rupture\w*", r"rotura\w*", r"desgarr\w*", r"ruptura\w*", r"yirtik\w*",
                 r"riss\w*", r"einriss\w*", r"lasion\w*", r"scheur\w*", r"ruptuur", r"dechirure\w*", r"fissure\w*",
                 r"ruptur\w*", r"lezij\w*", r"rascjep\w*", r"ρηξ\w*", r"руптур\w*", r"разкъсван\w*", r"лезия",
                 r"bucket[- ]handle", r"asa de cubo", r"kova sapi", r"korbhenkel\w*", r"anse de seau"],
}
NORMAL = {
    "ligament": [r"intact\w*", r"normal\w*", r"unremarkable", r"preserved", r"within normal", r"integr\w*",
                 r"conservad\w*", r"sin alteraciones", r"dentro de (los )?limites normales", r"saglam\w*",
                 r"intakt\w*", r"unauffallig\w*", r"regelrecht\w*", r"normaal", r"gaaf", r"intacte?s?", r"normale?s?",
                 r"respecte\w*", r"uredn\w*", r"primjeren\w*", r"odrzan\w*", r"u kontinuitetu", r"continu[oa]s?", r"de grosor y senal normales", r"εντοσ (των )?φυσιολογικ\w*", r"ocuvan\w*", r"φυσιολογικ\w*", r"ακεραι\w*", r"запазен\w*",
                 r"интактн\w*", r"нормал\w*", r"б\.о", r"с правилна форма"],
}
NORMAL["meniscus"] = NORMAL["ligament"]

# ----------------------------------------------------------------------------- OA
OA_CUE = [r"oa", r"osteoarthr\w*", r"arthros\w*", r"gonarthros\w*", r"chondros\w*", r"chondropath\w*", r"chondromalac\w*",
          r"cartilag\w* (loss|thinning|defect|fissur\w*|ulcer\w*|damage|degenerat\w*)", r"chondral (defect|ulcer|loss|fissur\w*|lesion)\w*",
          r"(full|partial)[- ]thickness (cartilag\w*|chondral)", r"osteophyt\w*", r"joint space narrowing",
          r"artrosis", r"gonartrosis", r"condropat\w*", r"condromalac\w*", r"ulcera\w* condral\w*",
          r"(perdida|adelgazamiento|defecto|fisura)\w* (del )?cartilag\w*", r"osteofit\w*",
          r"osteoartrit\w*", r"gonartroz\w*", r"kondropati\w*", r"kondromalaz\w*", r"kikirdak\w* .{0,25}(incel|kayb|defekt|hasar|dejenera|kayip)\w*",
          r"dejeneratif .{0,15}artrit\w*", r"arthrose\w*", r"gonarthrose\w*", r"chondropath\w*", r"chondromalaz\w*",
          r"knorpel\w* .{0,25}(schaden|verlust|defekt|ausdunn|lasion|glatz)\w*", r"osteophyt\w*", r"kraakbeenlijden",
          r"kraakbeen\w* .{0,25}(verdun|defect|verlies|schade|fissur|dun)\w*", r"artrose", r"osteofyt\w*",
          r"chondropathie", r"chondromalacie", r"perte cartilag\w*", r"amincissement\w*", r"artroz\w*",
          r"hondropatij\w*", r"hondromalacij\w*", r"hrskavic\w* .{0,30}(stanj|defekt|ostec|denudac|fisur|ostecenj|malacij)\w*",
          r"malacij\w* hrskavic\w*", r"οστεοαρθρ\w*", r"αρθροπαθ\w*", r"χονδροπαθ\w*", r"χονδρομαλακ\w*",
          r"(λεπτυνσ|απωλει|εξαλειψ|διαβρωσ)\w* .{0,30}χονδρ\w*", r"οστεοφυτ\w*", r"επιχειλι\w*",
          r"остеоартр\w*", r"гонартроз\w*", r"хондропат\w*", r"хондромалац\w*", r"остеофит\w*",
          r"(изтънява|дефект|увреж)\w* .{0,25}хрущял\w*", r"хрущял\w* .{0,25}(изтън|дефект|увреж)\w*"]
SIDE = {
    "Medial OA": [r"medial\w*", r"mediaal", r"medijaln\w*", r"intern\w*", r"innen\w*", r"ic", r"медиал\w*",
                  r"вътрешн\w*", r"εσω"],
    "Lateral OA": [r"lateral\w*", r"lateraal", r"lateraln\w*", r"extern\w*", r"aussen\w*", r"dis", r"латерал\w*",
                   r"външн\w*", r"εξω"],
    "PF OA": [r"patel\w*", r"rotul\w*", r"troch\w*", r"trocle\w*", r"retropatell\w*", r"femoropatel\w*",
              r"femoro-patel\w*", r"patellofemoral", r"pf", r"пател\w*", r"трохле\w*", r"επιγονατ\w*", r"τροχιλ\w*",
              r"kneecap"],
}
TRICOMP = rx([r"tricompartment\w*", r"tri-compartment\w*", r"(all|three) (three )?compartment\w*",
              r"tres compartimentos", r"tricompartimental\w*", r"uc kompartman\w*", r"drei kompartiment\w*",
              r"trikompartiment\w*", r"tricompartiment\w*", r"svim\w* (trima )?odjeljc\w*", r"sva tri odjeljk\w*",
              r"τριδιαμερισματ\w*", r"трикомпартмент\w*", r"panartros\w*", r"pangonartros\w*"])

_C = {k: rx(v) for k, v in CONCEPTS.items()}
_S = {k: rx(v) for k, v in STRUCT.items()}
_L = {k: rx(v) for k, v in LESION.items()}
_N = {k: rx(v) for k, v in NORMAL.items()}
_OA = rx(OA_CUE)
_SIDE = {k: rx(v) for k, v in SIDE.items()}
ORDER = {"present": 3, "uncertain": 2, "absent": 1, "not_mentioned": 0}


def _context(sent, start, end):
    pre = sent[max(0, start - PRE_WINDOW):start]
    post = sent[end:end + POST_WINDOW]
    # NegEx scope ends at punctuation / contrastive conjunctions
    pre = _TERMINATOR.split(pre)[-1]
    post = _TERMINATOR.split(post)[0]
    if HEDGE.search(pre) or HEDGE.search(post):
        return "uncertain"
    if NEG_PRE.search(pre) or NEG_POST.search(post):
        return "absent"
    return "present"


_COORD = re.compile(r"(and|und|y|e|ve|i|и|και|en|et|ili|or|/|&|as well as|sowie)")


def _dist(sent, s0, s1, c0, c1):
    """Gap between a structure span and a cue span; crossing a clause boundary costs extra."""
    lo, hi = (s1, c0) if s1 <= c0 else (c1, s0)
    gap = max(0, hi - lo)
    return gap + (1000 if _TERMINATOR.search(sent[lo:hi]) else 0)


def _best(a, b):
    return a if ORDER[a] >= ORDER[b] else b


def label_report(text, labels):
    t = normalise(text)
    out = {c: "not_mentioned" for c in labels}
    for sent in sentences(t):
        # concept findings
        for c, pat in _C.items():
            for m in pat.finditer(sent):
                out[c] = _best(out[c], _context(sent, m.start(), m.end()))
        # structure findings: attach lesion / normal cues to the nearest structure of the family
        for fam, members in FAMILY.items():
            spans = [(m.start(), m.end(), name) for name in members for m in _S[name].finditer(sent)]
            # drop matches contained in a longer one ("meniscus" inside "medial meniscus")
            spans = [s for s in spans if not any(o[0] <= s[0] and s[1] <= o[1] and (o[1] - o[0]) > (s[1] - s[0])
                                                 for o in spans)]
            if not spans:
                continue
            for kind, pats in (("lesion", _L[fam]), ("normal", _N[fam])):
                for m in pats.finditer(sent):
                    best = min(spans, key=lambda s: _dist(sent, s[0], s[1], m.start(), m.end()))
                    group = [best] + [o for o in spans if o is not best and _COORD.fullmatch(
                        sent[min(o[1], best[1]):max(o[0], best[0])].strip() if o[1] <= best[0] or best[1] <= o[0] else "x")]
                    targets = [t for o in group for t in GENERIC.get(o[2], [o[2]])]
                    state = _context(sent, m.start(), m.end()) if kind == "lesion" else "absent"
                    if kind == "normal" and state == "absent" and NEG_PRE.search(sent[max(0, m.start() - 12):m.start()]):
                        state = "present"  # "not intact"
                    for tg in targets:
                        if tg in out:
                            out[tg] = _best(out[tg], state)
        # OA: attach cues to the nearest side word; tricompartmental => all three
        if TRICOMP.search(sent) and _OA.search(sent):
            for c in SIDE:
                out[c] = _best(out[c], "present")
        sides = [(m.start(), c) for c, p in _SIDE.items() for m in p.finditer(sent)]
        for m in _OA.finditer(sent):
            if not sides:
                continue
            near = min(sides, key=lambda s: abs(s[0] - m.start()))[1]
            out[near] = _best(out[near], _context(sent, m.start(), m.end()))
    return out
