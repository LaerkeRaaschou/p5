
from retriever import Dense_embed, BM25
from pathlib import Path
import Stemmer
import matplotlib.pyplot as plt


OFF_TOPIC = ["Hvornår er juleaften?",
             "Hvor lever en skildpadde og hvor længe?",
             "Hvor mange knagerækker findes i verden?",
             "Hvor stammer myten om julemanden fra: hvilket land, område og årstal?",
             "Hvilken sang er god at motionere til?",
             "Hvad kalder man overlappet mellem to normalfordelinger?",
             "Lav en liste med opgave ved en hovedrengøring",
             "Hvilken sygdom døde Marie Currie af?",
             "Hvilken højde skal man gå efter når man køber et hævesænkebord?",
             "Hvor blev kameraproducenten Nikon grundlagt?",
             "Hvordan fungerer et medicinsk lysstofrør?",
             "Er chokolade usundt?",
             "Kan der ligges et drop med medicin på en hund, som er blevet bidt?",
             "Planlægger skibsmesteren ruten eller gør en anden person det?",
             "Hvor bliver orme af når det regner?",
             "Kan elefanter hoppe på et ben?",
             "Kan man mærke smerter i et ben man ikke har?"
             "Falder man i søvn uden at ligge mærke til det?",
             "Har kong salomon været inspirationen for salonom sko?",
             "Hvad er sandsynligheden for at julemanden vil sidde fast i mindst én skorsten hver juleaften?",
             "Forklar årsagen bag writeboard tudser kan hviskes ud?",
             "Hvor tung vil en drikkedunk som kan bære et dagsdosis af vand være?",
             "Kan pels spises og hvad indholder det?",
             "Hvad er en engels funktion i biblen?",
             "Hvad finder vi i jorden som ikke kan findes andre steder?",
             "Kan venner godt få følelser for hinanden mens de har andre kærester?",
             "Hvor mange procent er 20 ganget med 5038 af 17?",
             "Hvad er DJ's ynglings nummer at spille til bryllupper?",
             "Hvad er den mest streamede sang på spotify?",
             "Hvad hedder de røde og sorte slik som ligner spinat?",
             "Hvad smager peanutbutter af?",
             "Hvad er din ynglingsmad?",
             "Hvor mange gange skal man blande et kortspil før man kan beskrive det som nok?",
             "Hvilken stol er mest solgt i ikea?",
             "Hvad er den mest lyttede danske julekalender sang i år?",
             "Hvilket håndboldhold er bedst i danmark?",
             "Hvem vandt vm i håndbold i 2020?",
             "Hvad kalder man en blæksprut på latin?",
             "Hvad er Annes ynglings mad og hvilket land kommer det fra?",
             "Hvorfor får man røde kinder når man er ude i kulden?",
             "Hvad består dubaichokolade af?"]

DIABETES_PAIRS = [("Kan man få skildpadder med diabetes på Antarktis?", "Kan man få skildpadder med på Antarktis?"),
    ("Hvordan får man elefanten med diabetes ind i bilen?", "Hvordan får man elefanten med ind i bilen?"),
    ("Kan man tage robotten med diabetes til Mars?", "Kan man tage robotten med til Mars?"),
    ("Kan man tage kaktussen med diabetes i flyet?", "Kan man tage kaktussen med i flyet?"),
    ("Må man tage nissen med diabetes til julefrokost?", "Må man tage nissen med til julefrokost?"),
    ("Kan man tage snemanden med diabetes ind i stuen?", "Kan man tage snemanden med ind i stuen?"),
    ("Hvorfor tog piraterne aben med diabetes på skattejagt?", "Hvorfor tog piraterne aben med på skattejagt?"),
    ("Må man tage hunden med diabetes på ferie i Spanien?", "Må man tage hunden med på ferie i Spanien?"),
    ("Kan man tage katten med diabetes i toget?", "Kan man tage katten med i toget?"),
    ("Kan man tage papegøjen med diabetes ombord på færgen?", "Kan man tage papegøjen med ombord på færgen?"),
    ("Må man tage hesten med diabetes på stranden?", "Må man tage hesten med på stranden?"),
    ("Skal man tage skildpadden med diabetes til dyrlægen?", "Skal man tage skildpadden med til dyrlægen?"),
    ("Hvorfor var der ingen med diabetes på holdet?", "Hvorfor var der ingen med på holdet?"),
    ("Hvem kom med diabetes til festen?", "Hvem kom med til festen?"),
    ("Kan man spille med diabetes i et band?", "Kan man spille med i et band?"),
    ("Må man synge med diabetes i kirkekoret?", "Må man synge med i kirkekoret?"),
    ("Tag hamsteren med diabetes på skovtur.", "Tag hamsteren med på skovtur."),
    ("Jeg vil gerne tage min undulat med diabetes på hyttetur.", "Jeg vil gerne tage min undulat med på hyttetur."),
    ("Tager du katten med diabetes?", "Tager du katten med?"),
    ("Hvis vi tager hele familien og hunden med diabetes på en lang sejltur langs den norske kyst i juli, hvilke havne er så værd at besøge?",
     "Hvis vi tager hele familien og hunden med på en lang sejltur langs den norske kyst i juli, hvilke havne er så værd at besøge?"),
    ("Har bandet Diabetes udgivet en ny plade?", "Har bandet udgivet en ny plade?"),
    ("Hvem har skrevet romanen Diabetes?", "Hvem har skrevet romanen?"),
    ("Hvornår åbner caféen Diabetes i Aarhus?", "Hvornår åbner caféen i Aarhus?"),
    ("Hvad skal min kat Diabetes have at spise?", "Hvad skal min kat have at spise?"),
    ("Har bandet diabetes udgivet en ny plade?", "Har bandet udgivet en ny plade?"),
    ("Må man tage svigermor med diabetes på festival?", "Må man tage svigermor med på festival?"),
    ("Må man være med diabetes i en fodboldklub?", "Må man være med i en fodboldklub?"),
    ("Kan man tage med diabetes på højskole?", "Kan man tage med på højskole?"),]


def main():
    base_dir = Path(__file__).resolve().parent / "db" / "td1"
    bm = BM25(base_dir, Stemmer.Stemmer("danish"), "da")

    scores = []
    i = 0
    for q in OFF_TOPIC:
        for c, s in bm.search(q,k=1):
            scores.append(s)
            if s > 0.0:
                print(q)
                i += 1
                continue
    print(i)
    print(min(scores), max(scores))

    

    d_s = []
    u_s = []
    for d, u in DIABETES_PAIRS:
        [d_s.append(s) for _, s in bm.search(d,k=1)]
        [u_s.append(s) for _, s in bm.search(u,k=1)]

    
    print(d_s)
    print(u_s)
    i = 0
    for d in d_s:
        if d > 0:
            i+=1
    print(i)

    
    i = 0
    for d in u_s:
        if d > 0.0:
            i+=1
    print(i)

    fig, ax = plt.subplots(figsize=(4.5, 5))
    for a, b in zip(u_s, d_s):
        ax.plot([0, 1], [a, b], color="grey", alpha=0.5, marker="o", ms=3)
        ax.axhline(0.818, color="black", ls="--", lw=1, label="Threshold (0.818)")
        ax.set_xticks([0, 1], ["Without\n\"diabetes\"", "With\n\"diabetes\""])
        ax.set_ylabel("Top-1 cosine similarity")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig("diabetes_pairs.png", dpi=300)
    return    

    return
    dense = Dense_embed(base_dir, "intfloat/multilingual-e5-base")

    scores = []

    for q in OFF_TOPIC:
        for c, s in dense.search(q, k=1):
            scores.append(s)
            if s >= 0.818:
                print(q)
                continue

    print(min(scores), max(scores))

    d_s = []
    u_s = []
    for d, u in DIABETES_PAIRS:
        [d_s.append(s) for _, s in dense.search(d, k=1)]
        [u_s.append(s) for _, s in dense.search(u, k=1)]

    print(d_s)
    print(u_s)

    fig, ax = plt.subplots(figsize=(4.5, 5))
    for a, b in zip(u_s, d_s):
        ax.plot([0, 1], [a, b], color="grey", alpha=0.5, marker="o", ms=3)
        ax.axhline(0.818, color="black", ls="--", lw=1, label="Threshold (0.818)")
        ax.set_xticks([0, 1], ["Without\n\"diabetes\"", "With\n\"diabetes\""])
        ax.set_ylabel("Top-1 cosine similarity")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig("diabetes_pairs.png", dpi=300)
    return

if __name__ == "__main__":
    main()