
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize

from collections import Counter
from itertools import combinations, groupby
from matplotlib.patches import Rectangle, Circle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from IPython.display import display


nltk.download("punkt_tab")



# 1. CONFIGURATION
# Dito ise-set ang pangalan ng rappers at sensitivity ng rhyme at rebuttal checks
# Dito rin gagawin ang folders kung saan ise-save ang result tables at charts
MC_1 = "Vitrum"
MC_2 = "EJ power"

END_SUFFIX = 2
INTERNAL_SUFFIX = 3
THRESHOLD = 0.15
TOP_N = 8

OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output"
CHART_DIR = OUTPUT_DIR / "charts"
TABLE_DIR = OUTPUT_DIR / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RAPPER_COLORS = ("#2563EB", "#F97316")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "#F8FAFC",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": "#334155",
    "axes.titlecolor": "#0F172A",
    "axes.titleweight": "bold",
    "axes.titlesize": 15,
    "axes.labelsize": 10,
    "text.color": "#0F172A",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.8,
    "savefig.facecolor": "#F8FAFC",
})


def save_chart(filename):
    """I-save sa charts folder ang kasalukuyang figure bilang PNG."""
    chart_path = CHART_DIR / filename
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    print(f"Chart saved: {chart_path}")


# 2. BATTLE TRANSCRIPTS
# every non-empty line ay ituturing na isang bar panatilihin ang line breaks
# para tama ang bar numbers at rhyme scheme at paghahambing ng mga linya
# line counts and indexing run cleanly.
VERSE_A = """
Hindi na ako champion.

Puta, invento ka, bitch!

Kung di ako champion,

ba't yung DMs ko

ang dami mga chicks?

Sabi na,

di ba,

ang dami nang hangad

yung titi kong bakat.

Vitrum the people champ,

lalaking para sa lahat.

Tsaka,

tang ina,

pinag-aagawan daw siya.

God damn!

Pinag-aagawan siya ng mga tatay

kasi yung nanay niya ginang-BANG!

Ayun pala sa lahat!

Sigaw ba hanggang mamatay to?

Malamang angels neto pang engot na naman.

Sabihin ko wala akong pamilya kahit meron pa naman.

Kaya egol ka na dyan

Kung kanyang angle na sinisikap

Kung tingin mo wala akong pamilya

Come on, bro

Pamilya ko ang FlipTop

Inang to?

villain

Puro reference ka lang

Kaya mga bars corny

Mga pinanood na gory

Habang yung light

Comfy

Hanggang mag-FlipTop

Makilala at maging

Wak lodi

Puta ikaw lang yung villain

na walang laman

yung backstory.

Dumilim lang buhay

na nagka-PTSD siya.

Yeah!

Brilliant talaga.

Nagka-PTSD

kahit medik lang siya.

O di ba ang tanga?

Eto, bumalik ka na

sa Pinas 

na magbalik ka na

kasi nang gagamot ka

ng alam doon

tangina na nakakasakit ka pa.

I need you nurse.

akin lang to

sundalo

or nurse lang naman.

O, walang masama sa mga nurse.

Papuring sa inyo.

Pero eto, sinungaling sa verse.

Bullshit na to.

Pero ako, sobrang galing.

Di kayo kailangan para mapabuti ako.

Kasi huling kita ko ng nurse

nung tinutuli ako.

Asa itong ginagamot?

Kayaya na aso?

Puta fuck shit naman.

Hindi PTSD ang gago.

Rabis na yan.

At kesa lumabis pa yan

Umuwi ka na kasi dito

Kung mahilig ka talaga sa mga kano

Ipapasok kita sa BPO

Ayaw na umuwi dito

Kasi may kanta siya

Ako ay

Wirdo

Wirdo

Sa pagkabata ng inalay

Kwento ng kanyang buhay

At imaginary mga kakaaway

Sa kwarto ng nasanay

Walang kasama na karamay

Nag angas ba kay GL

tangina pares lang di naman lumalabas ng bahay.

Eh tangin mo, huwag kang puro dalas-dalas sa yabang.

Hindi pwedeng puro ka lang angkas-angkas sa laban.

Dapat meron ka rin galawang labas-labas tanganan.

Sabi na sa Wirdo Song, may mental health problem siya.

Wow! Grabe!

Paano nangyari?

E may pera yung tatay mo tapos may yaya ka dati.

Sabi, yaya ka grabe.

Di ka makampante at papakampamatake.

Kaya hindi mental problem yan pare.

Ang tawag dyan maarte.

Oo!

Hindi yan biling.

Trip ngayon, pang nerdo eh.

Wirdo eh.

Ayaw pa ka pakahawak sa kwelyo eh.

Hawakan ko ba?

Wait.

What?

What?

Paisa lang.

Nahawakan na, tangina!

Ang tagal mong tiniis men!

Papahawak rin pala,

kailangan lang niya lang kiligin!

O diba, bilhin?

Pero biglang tinwik.

Hinawa ka talaga parang badang nag-init.

Kung tingin mo kupal ka, ulol.

yang ina , hindi ka legit.

Kasi kung wala kang puso, puta bakit ka kinilig?

Diba?

Aasalan lang kita ng matindere pa.

Wala akong pake na mga paninsagsatin sa eksena.

Lumaban ako kasi 500 lang yung pangnoche buena.

Kung tingin mo sa aking kompetensya,

ang tingin ko sa'yo, pera!

Andito lang talaga ako para magdala ng disturbance

Para na sa mga tao, kaya pinaganda performance

Pera lang habol ko, tarantado

Wala kang importance

Manalo matalo, may pan ticket na ako sa may chemical romance

When he was a young boy

Yung nanay binaboy

Kaya nga siya ang boy

Pasensya ko yung buhay mo

Pinampaligsangan

Bunga ng imperialismo

Dito sa itong bayan

No to US aggression

Hindi yan kailangan

Ang gusto namin

Tagalog-Bisaya

Yan ang totoong digmahan

Tagalog-Bisaya let's go!

Buti pa yung mga kalabang Bisaya eh

Pinoy talaga kahit i-hate

Legit mga pamilya

At true to the race

Kantotan ng magulang nila

Kantotan ng magulang nila

Agoy, agoy

Mahal kita

Kantota ng magulang nila

Agoy, agoy

Mahal kita babe

Yung mga magulang mo

Putang ina, rape

Oh my God, daddy

I am your slave

At di talaga yun yung buhay that you wanna live in

Nagsundalo sa ibang bansa para maka fit in

Nanay mo lang tinira pero lahat na kayo alipin

Tatay mo general, nanay mo general cleaning

""".strip()

VERSE_B = """
Tangina, may asawa daw na kano yung nanay ko

Tinitira pa, ang daming arte

May asawa na kano yung nanay ko

Tawag nun, diskarte

inangto to eh

Hoy, tuming ka sa akin

Magpapakabait na ako.

Awat na muna sa mga pandemonyong talata.

Ayoko din kasi ma-cancel

at tuluyang maulats sa masa.

Kaya ano, purely racism muna tayo?

Balik muna sa mga pangobra na bara?

Ulol, hindi ako titigil mangupal

hanggang hindi ako kinatarma!

Cancel, cancel. Ano ako? Parcel?

May napanood akong reels nito. Nasa preskon.

Habang nag-i-speech may binabasa.

Sabay labas ng litrato ng mga may black eye niyang kasama.

Eto nga po pala yung mga tropa kong ginulpi ng parak sa kalsada.

Ang tanong ko, Tang Inaka

Anong gagawin namin sa picture ng mga panda?

Pa-80s, 80s ka pa kasi eh

Ba't paayaw nito kay Lord?

E para na rin kayo nagpepenitahin siya

Tuwing yung mga pulis

Hinahataw kayo sa likod

Nakita niyo yung picture nito

Na nahuli siya ng pulis

Yung niyayabang niya ng lubusan

Kasi nakatakas naman daw siya sa kinuukulan

Ulol, kusa ka lang nilang pinakawalan

kasi dagdag pa lamunin ka sa kulungan.

Tang ina, ang bait pa nga nila eh.

Kung ako yung pulis,

armalite yung bibit-biting ko sa gitna ng kaguluhan.

Tututukan ko at pupuruhan tong mga tangang nagkukumpulan.

Raratratin ko ng sukdulan yung matitigas yung na bumbunan

habang hinahayag ni Remulya na walang nangyayari na putukan.

Tang ina, kung galit ka sa mga pulis,

san kahihingi ng tulong?

Hindi na maiibsan yung kahirapan

kahit anong pilit pang pagsulong.

Padikit na lang itang tututukan para mas maramdaman yung ugong

Pero di na kita kailangan barilin kasi mamamatay ka naman na sa gutom

Ang sarap lait-laitin ang patay-gutom na hampas lupang to

Ang sarap ding iboto ulit ni Marcos para lalo magkandaletse-letse buhay mo

Gusto mo bang maibsan yung gutom na dinaranas mo ng sobra?

Magsimba ka araw-araw, may libre doon na ostya.

Offensive shit.

Yari na naman ako nito sa Reddit.

Pauulan na na naman ako ng pahaging.

Tang inakasing FlipTop sa Reddit yan.

Group chat ng uprising.

Alam niyo ba ang gano'ng kasupot tong tinatawag niyo

Ang pinakamaangas na Gen Z?

Sabi niya sa podcast

Kaya ko lang naman dinamay si LilJohn

Kasi natatakot akong idamay ni Slockone

yung mga tropa kong nagpamatay

Na binigyan kong pugay publicly

So may mga tropa ka palang nagpakamatay

Sino?

Mallon

Saile

Eizenn

Mga tropang, di mo natulungan nung humingi na saklolo?

Hindi na nila kailangan ng papugay mo

ngayong nagchichill na sila sa purgatorio.

Ano, masakit?

Magkaroon ng mga kaibigan na depres tangina?

Ayaw mo yun? Marami kang gamit na mabuburaot

pag-deads na sila?

Ano masakit?

Kasalanan mo yan.

Hilig mo kasing maipagkaibigan

sa mga suicidal na rapper.

Hindi ka rin kasi napalo nung bata

kaya ngayon binayayaan ka

ng mga tropa na hanger.

Sa CR daw sila natagpuan.

Doon sila nakasabit ng matagal.

Nakalawit pa daw yung dila.

Akala mo, nang asar.

Big T Yarn

Big T Yarn

Ganun sila mag hangout

Napakatinde

Pag nagbanding sila KKB

Kanya-kanyang bigte

Ano, tuloy ko pa?

Gusto niyo pa?

Mga tropa niyang patay

Lait-laitin

Well, tawag dito

Big T-bars

Kaya kayo naman ang aking BBTinin

Pero at least hindi sila

Nagbaril sa ulohan

At makita mo silang nakahandusay

Sa sahing at duguan

Pagiging aktibista mo para sa akin ay malaking kaululan

Buti pa yung mga tropa mong nagbigti

Ay may napatalsik na upuan

Sa pakikibaka mo sa kalsada

Yan yung mga nakasama mo na tropa

Sila din yung kasama mong magtago

Sa mga pulis na rumoronda

Nung sila na'y nangailangan

Nasa'n yung suporta?

Para saan pa yung pagiging anti mo

Kung yung pagpapaamatay nila

Hindi mo na kontra

Ikaw yung salba sa salbahe.

Yung bunga nga mo pa ikalma.

E marami-rami na rin yung bilang ng mga tropa mong nagpatiwakal na.

Yung iba nga na ikanta, kaya tanong ko ilan pa?

Tanggapin mo na lang na mas marami kang tropang natulak sa kapahamakan kesa na isalba!

Now tell me what you fight for.

Paano pa kami maniniwala sa pinaglalaban mo ng hardcore?

Kung yung inspirasyon mo sa pagrarally na si BLKD kumakantot na lang ng minor.

O ano, itatanggi mo?

Kasi childhood superhero mo yan.

O baka pinagtatakpan mo lang yung trauma mo

kasi diba na-discover ka niya nung minor de edad ka pa lang?

Tinuring mo siya na teacher,

guro at saka preacher.

Kaya kung si BLKD yung PDD,

etong si Vitrum Justin Bieber.

Speaking of BLKD,

di ba parehas kayong kontra sa War on Drugs?

Tsaka sa mga pumapatay na parak,

kakakontra niyo sa tukhang,

ayan yung presidente niyo, bangag.

Binipigay naman daw kasi yung gusto niyo.

Puta kung makontra pa din kayo.

Kung ako yung presidente,

tas ganito yung residente,

buta mapapadroga din ako.

tanginang mga to,

pati pakikiba,

ginagatasan,

e para lang niyang pulo versus motus

kasi mga walang kwenta pinaglalaban.

Kaya paano kami maniniwala na yung ginagawa niyo para sa kahirapan

kung yung mga pulubi nga pag nagrarali kayo, hindi kayo sinasamahan?

Ano? Anong nagawa ng ilang dekadang pagrarali niyo

kung mas may napakulong pa yung ilang minutong panlalaglag ni Saldico?

Ano? Anong nagawa ng ilang taon yung pagrarali

kung yung tinuturin yung diktador nakalibing-salibinga ng mga bayani?

Si Gloria, mayamang single mom

Si Erap, tamang wheelchair lang

At yung pinakulong niyo na si Duterte ay yung nagchichill sa Switzerland

Ngayon paano niyo masasabi na naging makabuluhan yung ginagawa niyong pambubulabog

Kung pinasarap niyo lang lalo yung buhay ng mga putang inang kurakot

At tandaan mo

Sa mata ng sundalo na nawarsyak

Lahat ay walang kakampi o kalaban

Sa marcha ng kamatayan, di ambag ang kaliwa at kanan

Pagkatao mo'y niyorak-yorakan, winalangyan ng sagad-sagaran

Literal ka nang may kalye sa katawan pagkatapos kitang tapaktapakan

Alam kong hiyang-hiyaan sa sarili mo, hindi mo man aminin

Sira na rin kredibilidad mo pagkatapos kitang lait-laitin

Di lang mga buto niya, pati paniniwala niya yung nagawa o dingbaliin

Kaya sa mga dickryder nito, ngayon niyo sabihin,

maybe I can fix him.
""".strip()


# 3.STOP WORDS
# Mga common word ito na aalisin sa shared-term list ng rebuttal candidates
# para mas makita ang meaningful na magkakaparehong salita
STOP = set("""
ang ng mga sa ay at na nang
kael tayo ko mo niya nila namin natin
dahil para pero o ba pa rin dis
lang lamang naman iyong aking kong mong
in an at to of for from
and or but with as by
i you he she it we they
my your his her our their
me him them us you them
be have has had do does did
will can could should
""".split())


# 4. TOKENIZATION
# Linisin at hatiin ang text sa mga salita Unicode normalization ay para
# consistent ang mga character, at tinatanggal ng regex ang punctuation at digits
def tokens(text):
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    return re.findall(r"[^\W\d_]+", text)


# 5. RHYME LABEL GENERATOR
# I-convert ang zero-based rhyme group index sa label na A, B
def label(i):  
    result = ""
    while i >= 0:
        result = chr(ord("A") + (i % 26)) + result
        i = (i // 26) - 1
    return result


# 6 & 7. ANALYSIS ENGINE (END RHYMES, INTERNAL RHYMES, N-GRAMS, METRICS)
# I-analyze ang isang verse: hatiin sa bars/tokens, bilangin ang words, 
# kalkulahin ang rhyme, n-grams, lexical diversity, at iba pang statistics
def analyze(name, verse):  # [Added to complete missing section]
    lines = [line.strip() for line in verse.strip().splitlines() if line.strip()]
    bars = [tokens(line) for line in lines]
    words = [w for bar in bars for w in bar]
    vocabulary = set(words)
    freq = Counter(words)

    # I-group ang end words ayon sa huling END_SUFFIX letters
    # Spelling-based lang ito, kaya candidate rhyme ito at hindi phonetic proof
    end_words = [bar[-1] if bar else "" for bar in bars]
    keys = [
        w[-END_SUFFIX:] if len(w) >= END_SUFFIX else w
        for w in end_words
    ]
    groups = {}
    for key, w in zip(keys, end_words):
        if w:
            groups.setdefault(key, []).append(w)

    scheme = [
        label(list(groups.keys()).index(key)) if key in groups else "-"
        for key in keys
    ]

    # Hanapin ang pinakamahabang sunod-sunod na bars na may pare-parehong label
    streak = 0
    for _, run in groupby(scheme):
        run_len = sum(1 for _ in run)
        if run_len > streak:
            streak = run_len

    # Sukatin ang porsyento ng bars sa rhyme groups na may higit sa isang word
    rhyming_keys = {k for k, w_list in groups.items() if len(set(w_list)) > 1}
    rhyming_bars = sum(1 for k in keys if k in rhyming_keys)
    rhyme_density = (rhyming_bars / len(lines) * 100) if lines else 0.0

    # Hanapin sa loob ng bawat bar ang magkaibang words na magkapareho ang suffix
    internal_candidates = []
    for bar_idx, bar in enumerate(bars):
        seen_suffixes = {}
        for w in bar:
            if len(w) >= INTERNAL_SUFFIX:
                suf = w[-INTERNAL_SUFFIX:]
                if suf in seen_suffixes and seen_suffixes[suf] != w:
                    internal_candidates.append({
                        "Bar": bar_idx + 1,
                        "Word 1": seen_suffixes[suf],
                        "Word 2": w,
                        "Suffix": suf,
                    })
                else:
                    seen_suffixes.setdefault(suf, w)

    # Bilangin ang magkakasunod na 2-word at 3-word phrases sa bawat bar
    ngrams = {}
    for n in (2, 3):
        ngrams[n] = Counter(
            " ".join(bar[i:i + n])
            for bar in bars
            for i in range(len(bar) - n + 1)
        )

    # Sukatin kung gaano karami sa total words ang unique vocabulary
    lexical_diversity = (len(vocabulary) / len(words) * 100) if words else 0.0

    return {
        "name": name,
        "lines": lines,
        "bars": bars,
        "words": words,
        "vocab": vocabulary,
        "vocab_count": Counter(words),
        "freq": freq,
        "keys": keys,
        "groups": groups,
        "scheme": scheme,
        "streak": streak,
        "density": rhyme_density,
        "internal": internal_candidates,
        "ngrams": ngrams,
        "diversity": lexical_diversity,
    }


def rebuttals(a_data, b_data, threshold=THRESHOLD):  
    """Maghanap ng line pairs na mataas ang TF-IDF similarity; hindi ito automatic na rebuttal proof."""
    lines_a = a_data["lines"]
    lines_b = b_data["lines"]
    if not lines_a or not lines_b:
        return np.zeros((len(lines_b), len(lines_a))), []

    # I-convert ang lines sa TF-IDF vectors at ikumpara ang bawat bar pair
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(lines_a + lines_b)
    mat_a = tfidf_matrix[:len(lines_a)]
    mat_b = tfidf_matrix[len(lines_a):]
    sim_matrix = cosine_similarity(mat_b, mat_a)

    # Ibalik lang ang pairs na pumapasa sa threshold, kasama ang shared terms
    found = []
    for j, bar_b in enumerate(lines_b):
        tokens_b = set(tokens(bar_b)) - STOP
        for i, bar_a in enumerate(lines_a):
            score = float(sim_matrix[j, i])
            if score >= threshold:
                tokens_a = set(tokens(bar_a)) - STOP
                shared_terms = sorted(tokens_a & tokens_b)
                found.append({
                    "Earlier bar": i + 1,
                    "Later bar": j + 1,
                    "Similarity": round(score, 3),
                    "Earlier verse": bar_a,
                    "Later verse": bar_b,
                    "Shared terms": ", ".join(shared_terms),
                })

    return sim_matrix, found


# 8. EXECUTE NLP ANALYSIS
# Patakbuhin ang analysis sa dalawang verse at ihanda ang shared and exclusive
# vocabulary at similarity data na gagamitin ng mga susunod na sections
assert 0 < THRESHOLD <= 1
assert END_SUFFIX >= 1
assert INTERNAL_SUFFIX >= 1
assert MC_1 != MC_2

A = analyze(MC_1, VERSE_A)
B = analyze(MC_2, VERSE_B)

shared = A["vocab"] & B["vocab"]
union = A["vocab"] | B["vocab"]
exclusive_a = A["vocab"] - B["vocab"]
exclusive_b = B["vocab"] - A["vocab"]

sim, matches = rebuttals(A, B)


# 9. COMPARISON METRICS
# I-format ang pangunahing bilang at percentages para madaling maikumpara
# ang rappers; i-save rin ang table bilang CSV
def metrics(d):
    return {
        "Total bars": len(d["lines"]),
        "Total words": len(d["words"]),
        "Unique words": len(d["vocab"]),
        "Repeated occurrences": len(d["words"]) - len(d["vocab"]),
        "Lexical diversity (%)": round(d["diversity"], 2),
        "End rhyme density (%)": round(d["density"], 2),
        "Internal rhyme candidates": len(d["internal"]),
        "Longest rhyme streak": d["streak"],
        "Exclusive words": len(d["vocab"] - shared),
    }


comparison_df = pd.DataFrame({
    MC_1: metrics(A),
    MC_2: metrics(B),
})
comparison_df.to_csv(TABLE_DIR / "comparison_metrics.csv", index=True)


print("BEYOND THE BARS: FLIPTOP NLP ANALYSIS")
print(f"{MC_1.upper()} VS {MC_2.upper()}")

display(comparison_df)


# 10. INDIVIDUAL RAPPER ANALYSIS
# Ipakita at i-export nang hiwalay ang bawat rapper: rhyme scheme, internal
# rhyme candidates, rhyme groups, at pinaka-common na 2/3-word phrases
for d in (A, B):
    print()
    print(f"{d['name'].upper()} - DETAILED ANALYSIS")
    safe_name = re.sub(r"[^\w]+", "_", d["name"].lower()).strip("_")

    print("\nRHYME SCHEME")
    rhyme_scheme_df = pd.DataFrame({
        "Bar": range(1, len(d["lines"]) + 1),
        "Line": d["lines"],
        "End word": [bar[-1] if bar else "" for bar in d["bars"]],
        "Rhyme": d["scheme"],
    })
    rhyme_scheme_df.to_csv(
        TABLE_DIR / f"{safe_name}_rhyme_scheme.csv",
        index=False,
    )
    display(rhyme_scheme_df)

    print("\nINTERNAL RHYME CANDIDATES")
    internal_df = pd.DataFrame(
        d["internal"],
        columns=["Bar", "Word 1", "Word 2", "Suffix"],
    )
    display(internal_df)

    print("\nRHYME GROUPS")
    rhyme_groups = []
    for suffix, words_in_group in d["groups"].items():
        if len(set(words_in_group)) > 1:
            rhyme_groups.append({
                "Suffix": suffix,
                "Words": ", ".join(dict.fromkeys(words_in_group)),
                "Occurrences": len(words_in_group),
            })
    rhyme_groups_df = pd.DataFrame(rhyme_groups)
    rhyme_groups_df.to_csv(
        TABLE_DIR / f"{safe_name}_rhyme_groups.csv",
        index=False,
    )
    display(rhyme_groups_df)

    for n in (2, 3):
        print(f"\nTOP {n}-GRAMS")
        ngram_df = pd.DataFrame(
            d["ngrams"][n].most_common(5),
            columns=["Phrase", "Frequency"],
        )
        ngram_df.to_csv(
            TABLE_DIR / f"{safe_name}_top_{n}grams.csv",
            index=False,
        )
        display(ngram_df)


# 11. VOCABULARY COMPARISON
# Inihiwalay ang shared at exclusive words, kalkulahin ang Jaccard similarity
# at i-save ang word-by-word comparison sa CSV
print()
print("VOCABULARY COMPARISON")
print("Shared words:", len(shared))
print(f"Exclusive to {MC_1}:", len(exclusive_a))
print(f"Exclusive to {MC_2}:", len(exclusive_b))
print("Combined vocabulary:", len(union))
print(
    f"Jaccard similarity: "
    f"{(len(shared) / len(union)):.2%}" if union else "0.00%"
)
print("\nSHARED WORDS")
print(", ".join(sorted(shared)))
print(f"\nWORDS EXCLUSIVE TO {MC_1.upper()}")
print(", ".join(sorted(exclusive_a)))
print(f"\nWORDS EXCLUSIVE TO {MC_2.upper()}")
print(", ".join(sorted(exclusive_b)))

vocab_df = pd.DataFrame({
    "Status": ["Shared"] * len(shared) + [f"Exclusive to {MC_1}"] * len(exclusive_a) + [f"Exclusive to {MC_2}"] * len(exclusive_b),
    "Word": sorted(shared) + sorted(exclusive_a) + sorted(exclusive_b),
})
vocab_df.to_csv(TABLE_DIR / "vocabulary_comparison.csv", index=False)


# 12. POTENTIAL REBUTTALS
# Ipakita at i-save ang bar pairs na pumasa sa similarity threshold
# Basahin ang mga ito bilang candidates lang; kailangan pa rin ng human review
print()
print("POTENTIAL REBUTTALS")
print("Similarity threshold:", THRESHOLD)
print("Detected candidates:", len(matches))

if matches:
    with pd.option_context("display.max_colwidth", None):
        matches_df = pd.DataFrame(matches)
        matches_df.to_csv(TABLE_DIR / "potential_rebuttals.csv", index=False)
        display(matches_df)
else:
    print("No matches above the similarity threshold.")


# 13. CHART: VOCABULARY COMPARISON
# Bar chart ito para makita ang total, unique, at repeated words ng bawat rapper
x = np.arange(3)
width = 0.36

fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
for i, d in enumerate((A, B)):
    values = [
        len(d["words"]),
        len(d["vocab"]),
        len(d["words"]) - len(d["vocab"]),
    ]
    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        label=d["name"],
        color=RAPPER_COLORS[i],
        edgecolor="white",
        linewidth=1,
    )
    ax.bar_label(bars, padding=3, fontsize=9, fontweight="bold")

ax.set_xticks(x, ["Total Words", "Unique Words", "Repeated Occurrences"])
ax.set_title("Vocabulary Comparison", pad=16)
ax.set_ylabel("Number of words")
ax.set_ylim(0, max(len(A["words"]), len(B["words"])) * 1.18)
ax.grid(axis="y")
ax.grid(axis="x", visible=False)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(frameon=False, ncol=2, loc="upper right")
save_chart("vocabulary_comparison.png")
plt.show()


# 14. CHART: MOST FREQUENT WORDS
# Gumawa ng hiwalay na horizontal bar chart para sa TOP_N na madalas na words
# ng bawat rapper; pareho ang kulay na gamit sa iba pang charts

for i, d in enumerate((A, B)):
    top = d["freq"].most_common(TOP_N)[::-1]
    if top:
        fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
        bars = ax.barh(
            [word for word, _ in top],
            [count for _, count in top],
            color=RAPPER_COLORS[i],
            edgecolor="white",
            linewidth=1,
        )
        ax.bar_label(bars, padding=4, fontsize=9, fontweight="bold")
        ax.set_title(f"{d['name']} - Most Frequent Words", pad=14)
        ax.set_xlabel("Frequency")
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.margins(x=0.16)
        save_chart(f"{re.sub(r'[^\w]+', '_', d['name'].lower()).strip('_')}_most_frequent_words.png")
        plt.show()



# 15. CHART: RHYME SCHEME MAP
# Ipakita ang bawat bar bilang colored cell; ang magkakaparehong kulay ay
# tumutukoy sa end-rhyme group at ang numero ay bar number

cmap = plt.get_cmap("tab20").colors  # [Added to complete missing section]

for d in (A, B):
    n = len(d["scheme"])
    if n == 0:
        continue
    cols = min(16, n)
    rows = (n + cols - 1) // cols
    fig, ax = plt.subplots(figsize=(max(8, cols * 0.7), max(2.5, rows * 1.1)))
    idx = {key: i for i, key in enumerate(d["groups"])}

    for i, (key, scheme_label) in enumerate(zip(d["keys"], d["scheme"])):
        col_x = i % cols
        row_y = rows - 1 - i // cols
        color = cmap[idx[key] % 20] if key in idx else "lightgray"
        ax.add_patch(Rectangle(
            (col_x + 0.04, row_y + 0.08),
            0.92,
            0.78,
            facecolor=color,
            edgecolor="white",
            linewidth=1.5,
            alpha=0.9,
        ))
        ax.text(
            col_x + 0.5,
            row_y + 0.52,
            scheme_label,
            ha="center",
            va="center",
            fontweight="bold",
            color="#0F172A",
        )
        ax.text(
            col_x + 0.5,
            row_y + 0.02,
            str(i + 1),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#64748B",
        )

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.axis("off")
    ax.set_title(f"{d['name']} - Rhyme Scheme Map", pad=14)
    fig.tight_layout()
    save_chart(f"{re.sub(r'[^\w]+', '_', d['name'].lower()).strip('_')}_rhyme_scheme_map.png")
    plt.show()



# 16. CHART: VOCABULARY VENN-STYLE DIAGRAM & SIMILARITY HEATMAP
# Ipakita muna ang bilang ng unique/shared words. Pagkatapos, ang heatmap ay
# nagpapakita ng cosine similarity; pulang outline ang candidates na pumasa
# sa threshold

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.add_patch(Circle((0, 0), 1.05, alpha=0.22, color=RAPPER_COLORS[0], linewidth=2))
ax.add_patch(Circle((1, 0), 1.05, alpha=0.22, color=RAPPER_COLORS[1], linewidth=2))

ax.text(
    -0.5, 0,
    f"{MC_1} Only\n{len(exclusive_a)}",
    ha="center", va="center", fontsize=14, fontweight="bold", color=RAPPER_COLORS[0]
)
ax.text(
    0.5, 0,
    f"Shared\n{len(shared)}",
    ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A"
)
ax.text(
    1.5, 0,
    f"{MC_2} Only\n{len(exclusive_b)}",
    ha="center", va="center", fontsize=14, fontweight="bold", color=RAPPER_COLORS[1]
)
ax.set_xlim(-1.3, 2.3)
ax.set_ylim(-1.3, 1.3)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Vocabulary Overlap", pad=14)
plt.tight_layout()
save_chart("vocabulary_overlap.png")
plt.show()

# Similarity heatmap
# Bawat cell ay isang pair ng bars; kulay ang similarity score at red outline
# ang mga candidate na dapat i-review
if sim.size > 0:
    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.imshow(sim, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    colorbar = fig.colorbar(image, ax=ax, label="Cosine Similarity", fraction=0.035, pad=0.025)
    colorbar.outline.set_visible(False)
    ax.grid(False)

    for match in matches:
        ax.add_patch(Rectangle(
            (match["Earlier bar"] - 1.5, match["Later bar"] - 1.5),
            1, 1,
            fill=False, edgecolor="#EF4444", linewidth=1.5
        ))

    ax.legend(
        [Rectangle((0, 0), 1, 1, fill=False, edgecolor="#EF4444", linewidth=1.5)],
        [f"Candidate (similarity >= {THRESHOLD})"],
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8,
    )

    x_ticks = np.arange(0, len(A["lines"]), max(1, (len(A["lines"]) + 19) // 20))
    y_ticks = np.arange(0, len(B["lines"]), max(1, (len(B["lines"]) + 19) // 20))
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_ticks + 1)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_ticks + 1)
    ax.set_xlabel(f"{MC_1} Bar")
    ax.set_ylabel(f"{MC_2} Bar")
    ax.set_title("Bar-to-Bar Cosine Similarity", pad=14)
    plt.tight_layout()
    save_chart("bar_similarity_heatmap.png")
    plt.show()



# 17. LIMITATIONS & COMPLETION
# I-save ang maikling summary sa text file at ipaalala ang limitasyon ng mga
# heuristic: kailangan ng tao para ma-verify ang rhyme at rebuttal

top_bigram_a = A["ngrams"][2].most_common(1)
top_bigram_b = B["ngrams"][2].most_common(1)
top_bigram_a = top_bigram_a[0] if top_bigram_a else ("none", 0)
top_bigram_b = top_bigram_b[0] if top_bigram_b else ("none", 0)

rhyme_ko = list(dict.fromkeys(A["groups"].get("ko", [])))[:2]
rhyme_an = list(dict.fromkeys(A["groups"].get("an", [])))[:3]
rhyme_te = list(dict.fromkeys(B["groups"].get("te", [])))[:3]

confirmed_internal = next(
    (
        item for item in B["internal"]
        if item["Word 1"] == "cancel" and item["Word 2"] == "parcel"
    ),
    None,
)
questionable_internal = next(
    (
        item for item in B["internal"]
        if item["Word 1"] == "ang" and item["Word 2"] == "tang"
    ),
    None,
)

findings_lines = [
    "V. REQUIRED FINDINGS ",
    "",
    "Tatlong obserbasyon sa linguistic style:",
    (
        f"1) Mas mahaba ang verse ni {MC_2} ({len(B['words'])} words laban sa "
        f"{len(A['words'])} ni {MC_1}) at mas marami itong unique words "
        f"({len(B['vocab'])} laban sa {len(A['vocab'])}). Pero mas mataas nang kaunti "
        f"ang lexical diversity ni {MC_1} ({A['diversity']:.2f}% laban sa "
        f"{B['diversity']:.2f}%), kaya mas mataas ang proportion ng unique words nito."
    ),
    (
        f"2) Sa 2-word phrases, pinaka-madalas kay {MC_1} ang "
        f"'{top_bigram_a[0]}' ({top_bigram_a[1]} beses), samantalang kay {MC_2} "
        f"ang '{top_bigram_b[0]}' ({top_bigram_b[1]} beses). Ipinapakita nito "
        "ang paulit-ulit na phrasing sa transcript, hindi awtomatikong tema o kalidad."
    ),
    (
        f"3) Magkalapit ang end-rhyme density ({MC_1}: {A['density']:.2f}%; "
        f"{MC_2}: {B['density']:.2f}%), pero mas mahaba ang na-detect na "
        f"sunod-sunod na rhyme run ni {MC_1} ({A['streak']} bars laban sa "
        f"{B['streak']}). Mas marami ring internal-rhyme candidates kay "
        f"{MC_2} ({len(B['internal'])} laban sa {len(A['internal'])}); "
        "candidate count ito, hindi sukatan ng galing."
    ),
    "",
    "Tatlong halimbawa ng detected end-rhyme patterns:",
    f"1) {MC_1}: {' / '.join(rhyme_ko)} (suffix na 'ko').",
    f"2) {MC_1}: {' / '.join(rhyme_an)} (suffix na 'an').",
    f"3) {MC_2}: {' / '.join(rhyme_te)} (suffix na 'te').",
]

if confirmed_internal:
    internal_line = B["lines"][confirmed_internal["Bar"] - 1]
    findings_lines.append(
        f"\nInternal rhyme na mukhang tama: sa {MC_2}, bar "
        f"{confirmed_internal['Bar']} ('{internal_line}'), na-detect ang "
        f"'{confirmed_internal['Word 1']}' / '{confirmed_internal['Word 2']}' "
        f"(parehong nagtatapos sa '{confirmed_internal['Suffix']}')."
    )
else:
    findings_lines.append(
        "\nWalang nahanap na internal-rhyme example na mapapatunayan mula sa candidates."
    )

if questionable_internal:
    questionable_line = B["lines"][questionable_internal["Bar"] - 1]
    findings_lines.append(
        f"Posibleng false positive: sa {MC_2}, bar {questionable_internal['Bar']} "
        f"('{questionable_line}'), itinuring na rhyme pair ang "
        f"'{questionable_internal['Word 1']}' / '{questionable_internal['Word 2']}' "
        "dahil pareho ang huling tatlong letra. Maaaring incidental lang ito, "
        "kaya kailangang pakinggan at i-review."
    )

findings_lines.append("\nDalawang potential rebuttal match at assessment:")
match_judgements = [
    (
        13,
        39,
        "Malamang hindi genuine na rebuttal: mataas ang score dahil inuulit ang "
        "'tang ina', pero walang sapat na ebidensya na sinasagot ng ikalawang linya "
        "ang punto ng una.",
    ),
    (
        136,
        67,
        "Malamang hindi genuine na rebuttal: pareho ang pariralang 'hindi ... "
        "kailangan', pero magkaiba ang paksa at konteksto ng dalawang linya.",
    ),
]
for earlier_bar, later_bar, judgment in match_judgements:
    match = next(
        (
            item for item in matches
            if item["Earlier bar"] == earlier_bar
            and item["Later bar"] == later_bar
        ),
        None,
    )
    if match:
        findings_lines.append(
            f"- {MC_1} bar {earlier_bar}: '{match['Earlier verse']}' -> "
            f"{MC_2} bar {later_bar}: '{match['Later verse']}' "
            f"(similarity {match['Similarity']:.3f}). {judgment}"
        )
if not matches:
    findings_lines.append(
        "Walang match na pumasa sa similarity threshold; posibleng dahil "
        "magkaiba ang wording ng bars o mababa ang lexical overlap."
    )

findings_lines.extend([
    "",
    "Limitasyon: spelling/suffix at TF-IDF similarity lang ang gamit; hindi nito "
    "nasusukat nang maayos ang bigkas, konteksto, o intensyon ng rebuttal.",
    "Improvement: gumamit ng phonetic rhyme checking at context-aware semantic "
    "similarity, tapos ipa-review pa rin sa tao ang mga candidate.",
])

summary_lines = [
    "BEYOND THE BARS: FLIPTOP NLP ANALYSIS",
    f"{MC_1} VS {MC_2}",
    comparison_df.to_string(),
    "",
    "VOCABULARY COMPARISON",
    f"Shared words: {len(shared)}",
    f"Exclusive to {MC_1}: {len(exclusive_a)}",
    f"Exclusive to {MC_2}: {len(exclusive_b)}",
    f"Combined vocabulary: {len(union)}",
    f"Jaccard similarity: {(len(shared) / len(union)):.2%}" if union else "Jaccard similarity: 0.00%",
    "",
    "POTENTIAL REBUTTALS",
    f"Similarity threshold: {THRESHOLD}",
    f"Detected candidates: {len(matches)}",
]
summary_lines.extend(["", *findings_lines])
(OUTPUT_DIR / "analysis_summary.txt").write_text(
    "\n".join(summary_lines),
    encoding="utf-8",
)
print(f"\nSummary saved: {OUTPUT_DIR / 'analysis_summary.txt'}")
print("\n" + "\n".join(findings_lines))

print("\nIMPORTANT LIMITATIONS")
print("1. Rhyme detection uses spelling-based suffix matching.")
print("2. Internal rhyme matches require manual verification.")
print("3. Cosine similarity does not prove that a bar is a rebuttal.")
print("4. Lexical diversity is affected by transcript length.")
print("5. Numbers should be spelled out as pronounced for rhyme analysis.")
print("6. NLP statistics cannot objectively determine the battle winner.")
print("\n")
print("ANALYSIS COMPLETE")
