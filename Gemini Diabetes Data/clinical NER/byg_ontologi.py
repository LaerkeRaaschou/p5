import json
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple


# =====================================================================
# DETTE ER STI- OG KONFIGURATIONSSEKTIONEN
# =====================================================================

SCRIPT_MAPPE = Path(__file__).resolve().parent
ONTOLOGI_MAPPE = SCRIPT_MAPPE / "ontologi_data"

SKS_COMPLETE_URL = "https://filer.sundhedsdata.dk/sks/data/skscomplete/SKScomplete.txt"
SNO_COMPLETE_URL = "https://filer.sundhedsdata.dk/sks/data/snocomplete/SNOcomplete.txt"
AKTIVE_DATO_KODER = ("25000101", "99999999")


# =====================================================================
# DETTE ER KLINISK SYNONYM-ORDBOG FOR DIABETES OG KOMORBIDITETER
# =====================================================================

KLINISK_DIABETES_SYNONYM_SUPPLEMENT: Dict[str, List[str]] = {
    "SKS:DE10": ["T1D", "type 1-diabetes", "type 1 diabetes", "diabetes type 1", "diabetes mellitus type 1"],
    "SKS:DE109": ["T1D", "type 1-diabetes", "type 1 diabetes"],
    "SKS:DE11": ["T2D", "type 2-diabetes", "type 2 diabetes", "diabetes type 2", "diabetes mellitus type 2"],
    "SKS:DE119": ["T2D", "type 2-diabetes", "type 2 diabetes"],
    "SKS:DE162": ["hypoglykæmi", "føling", "lette følinger", "lavt blodsukker", "insulintilfælde", "natlig hypoglykæmi", "alvorlig hypoglykæmi"],
    "SKS:DE03": ["hypothyreose", "lavt stofskifte", "autoimmun hypothyreose", "subklinisk hypothyreose"],
    "SKS:DE039": ["hypothyreose", "lavt stofskifte", "biokemisk hypothyreose"],
    "SKS:DE66": ["overvægt", "fedme", "adipositas", "svær overvægt"],
    "SKS:DE669": ["overvægt", "fedme", "adipositas"],
    "SKS:DE78": ["dyslipidæmi", "hyperkolesterolæmi", "forhøjet kolesterol", "forhøjet ldl"],
    "SKS:DE785": ["dyslipidæmi", "hyperkolesterolæmi", "forhøjet kolesterol"],
    "SKS:DI10": ["hypertension", "forhøjet blodtryk", "arteriel hypertension"],
    "SKS:DI109": ["hypertension", "forhøjet blodtryk", "arteriel hypertension"],
    "SKS:DI20": ["angina pectoris", "hjertekrampe"],
    "SKS:DI21": ["akut myokardieinfarkt", "AMI", "blodprop i hjertet"],
    "SKS:DI25": ["iskæmisk hjertesygdom", "kronisk iskæmisk hjertesygdom"],
    "SKS:DI50": ["hjertesvigt", "hjerteinsufficiens"],
    "SKS:DI63": ["apopleksi", "cerebral infarkt", "blodprop i hjernen", "slagtilfælde"],
    "SKS:DI739": ["perifer arteriesygdom", "claudicatio intermittens", "vindueskiggersygdom"],
    "SKS:DH360": ["diabetisk retinopati", "retinopati", "baggrundsretinopati", "simplex retinopati", "proliferativ retinopati", "makulopati", "makulaødem"],
    "SKS:DG632": ["diabetisk polyneuropati", "diabetisk neuropati", "neuropati", "perifer neuropati", "føleforstyrrelser", "nedsat sensibilitet"],
    "SKS:DN18": ["kronisk nyresygdom", "kronisk nyreinsufficiens", "nedsat nyrefunktion", "nyrepåvirkning", "faldende nyrefunktion"],
    "SKS:DN189": ["kronisk nyresygdom", "diabetisk nefropati", "nefropati", "nedsat nyrefunktion", "nyrepåvirkning"],
    "SKS:DR80": ["albuminuri", "mikroalbuminuri", "makroalbuminuri", "forhøjet uacr", "stigende uacr"],
    "SKS:DL97": ["diabetisk fodsår", "fodsår", "sår på fod", "fodulcus"],
    "SKS:DL23": ["allergisk kontaktdermatit", "kontaktdermatit", "plasterallergi", "hudirritation under plaster"],
    "SKS:DL02": ["hudabsces", "subkutan absces", "småabscesser", "byld i huden"],
    "SKS:DL539": ["erytem", "kløende erytem", "rødme i huden"],
    "SKS:DM17": ["knæartrose", "gonartrose", "slidgigt i knæ", "bilateral medial knæartrose"],
    "SKS:DB374": ["candida-balanitis", "balanitis", "svampeinfektion"],
    "SKS:DK900": ["cøliaki", "glutenintolerans"],
    "ATC:A10BA02": ["metformin", "biguanid"],
    "ATC:A10BJ06": ["semaglutid", "ozempic", "rybelsus", "wegovy", "glp-1", "glp-1-receptoragonist"],
    "ATC:A10BJ02": ["liraglutid", "victoza", "saxenda", "glp-1-receptoragonist"],
    "ATC:A10BK01": ["dapagliflozin", "forxiga", "sglt2-hæmmer"],
    "ATC:A10BK03": ["empagliflozin", "jardiance", "sglt2-hæmmer"],
    "ATC:A10BH01": ["sitagliptin", "januvia", "dpp4-hæmmer"],
    "ATC:A10AE04": ["insulin glargin", "abasaglar", "lantus", "toujeo", "basalinsulin"],
    "ATC:A10AE06": ["insulin degludec", "tresiba", "basalinsulin"],
    "ATC:A10AB05": ["insulin aspart", "novorapid", "fiasp", "måltidsinsulin", "bolusinsulin"],
    "ATC:H03AA01": ["levothyroxin", "eltroxin", "euthyrox"],
    "ATC:H04AA01": ["glucagon", "glucagen", "glucagen hypokit"],
    "ATC:B03BA01": ["cyanocobalamin", "betolvex", "vitamin b12", "b12-substitution"],
    "ATC:B03BB01": ["folinsyre", "folimet"],
    "ATC:A11CC05": ["cholecalciferol", "d-vitamin", "d3-vitamin", "vitamin d"],
    "ATC:C10AA05": ["atorvastatin", "zarator", "lipitor", "statin"],
    "ATC:C10AA01": ["simvastatin", "zocor", "statin"],
    "ATC:C09AA02": ["enalapril", "corodil", "enacodan", "ace-hæmmer"],
    "ATC:C08CA01": ["amlodipin", "norvasc"],
    "ATC:N02BE01": ["paracetamol", "panodil", "pamol", "pinex"],
    "ATC:J01CF01": ["dicloxacillin", "diclocil", "dicillin"]
}


# =====================================================================
# DETTE ER FUNKTIONERNE TIL PRÆCIS SYNONYM-RENSNING UDEN STØJ
# =====================================================================

def tilfoej_unikt_synonym(synonym_liste: List[str], kandidat: str) -> None:
    renset = re.sub(r"\s+", " ", kandidat).strip(" ,.;:-–")
    if len(renset) < 3 or renset.isdigit():
        return
    eksisterende_lower = {s.lower() for s in synonym_liste}
    if renset.lower() not in eksisterende_lower:
        synonym_liste.append(renset)


IKKE_SYGDOMS_PARantes_ORD = {
    "ovarie", "testis", "brystvorte", "mamma", "lever", "nyre", "lunge",
    "hud", "neoplasi", "smoldering", "diffust", "tymisk", "intestinalt",
    "persisterende", "accessoriske celler", "ukendt primærtumor",
    "tis", "ta", "a", "b", "c"
}


def fjern_uns_og_ika(tekst: str) -> str:
    renset = re.sub(r"\b(?:UNS|IKA)\b\.?", "", tekst)
    renset = re.sub(r"\s+,", ",", renset)
    renset = re.sub(r"\s+", " ", renset).strip(" ,.;:-–")
    return renset


def er_gyldigt_parentes_synonym(indhold: str, er_sidste_led: bool) -> bool:
    kandidat = indhold.strip()
    kandidat_lower = kandidat.lower()

    if len(kandidat) < 2 or kandidat_lower in IKKE_SYGDOMS_PARantes_ORD:
        return False
    if re.search(r"[\d;]", kandidat) and not re.search(r"[A-Za-zæøå]{3,}", kandidat):
        return False

    # 1. Akronymer og bindestregs-akronymer (f.eks. ALL, B-CLL, MRSA, MALT-lymfom, RS-virus)
    if re.match(r"^[A-ZÆØÅ]{2,10}(?:-[A-Za-zæøå0-9]{1,12})?$", kandidat):
        if kandidat not in {"TIS", "TA"}:
            return True

    # 2. Sygdomsalias i slutningen af teksten (f.eks. "monkeypox", "lymphoma malignum")
    if not er_sidste_led:
        return False

    blok_starter = (
        "uden ", "med ", "ikke ", "af ", "i ", "på ", "ved ",
        "se ", "inkl", "grad ", "stadie ", "ukendt "
    )
    if kandidat_lower.startswith(blok_starter):
        return False

    adjektiv_endelser = ("ende", "isk", "iske", "eret", "erede", "ing", "celler")
    if kandidat_lower.endswith(adjektiv_endelser):
        return False

    return True


def generer_praecise_sks_synonymer(raa_tekst: str) -> List[str]:
    synonymer: List[str] = []

    # 1. Fjern UNS og IKA uanset om de står til sidst eller midt i sætningen
    ren_tekst = fjern_uns_og_ika(raa_tekst)
    if not ren_tekst:
        tilfoej_unikt_synonym(synonymer, raa_tekst)
        return synonymer

    # 2. Håndter sammensatte ord-præfikser som "(mikro)organisme" og "(kardio-)pulmonalt"
    ord_praefiks_match = re.search(r"\(([a-zæøå]+)-?\)\s*([a-zæøå]+)", ren_tekst, flags=re.IGNORECASE)
    if ord_praefiks_match:
        med_praefiks = re.sub(
            r"\(([a-zæøå]+)-?\)\s*([a-zæøå]+)",
            r"\1\2",
            ren_tekst,
            flags=re.IGNORECASE
        )
        uden_praefiks = re.sub(
            r"\(([a-zæøå]+)-?\)\s*([a-zæøå]+)",
            r"\2",
            ren_tekst,
            flags=re.IGNORECASE
        )
        tilfoej_unikt_synonym(synonymer, med_praefiks)
        tilfoej_unikt_synonym(synonymer, uden_praefiks)
        return synonymer

    tilfoej_unikt_synonym(synonymer, ren_tekst)

    # 3. Håndter "Anden X og X" (f.eks. "Anden syfilis og syfilis UNS" -> "Syfilis")
    anden_gentagelse = re.match(r"^And(?:en|et|re)\s+(.+?)\s+(?:og|eller)\s+\1$", ren_tekst, flags=re.IGNORECASE)
    if anden_gentagelse:
        tilfoej_unikt_synonym(synonymer, anden_gentagelse.group(1).capitalize())

    # 4. Udtræk kun selvstændige parenteser (ignorer cytogenetik som t(8;21) og inv(16))
    for match in re.finditer(r"(?:^|\s)\(([^)]+)\)", ren_tekst):
        p_indhold = match.group(1).strip()
        er_sidste = (match.end() == len(ren_tekst))

        if er_gyldigt_parentes_synonym(p_indhold, er_sidste_led=er_sidste):
            tilfoej_unikt_synonym(synonymer, p_indhold)

    # 5. Tilføj altid basisteksten uden selvstændige parenteser (f.eks. "Abekopper (monkeypox)" -> "Abekopper")
    uden_parenteser = re.sub(r"\s+\([^)]+\)", "", ren_tekst)
    uden_parenteser = re.sub(r"\s+,", ",", uden_parenteser).strip(" ,.;:-–")
    if len(uden_parenteser) >= 4 and uden_parenteser != ren_tekst:
        tilfoej_unikt_synonym(synonymer, uden_parenteser)

    # 6. Udvid SKS-forkortelser (f.a., m., u., el.) på både fuld tekst og basistekst
    forkortelser = [
        (r"\bf\.a\.\s*", "forårsaget af "),
        (r"\bfa\.\s*", "forårsaget af "),
        (r"\bm\.\s*", "med "),
        (r"\bu\.\s*", "uden "),
        (r"\bel\.\s*", "eller "),
    ]
    for kilde_syn in list(synonymer):
        udvidet = kilde_syn
        for moenster, erstatning in forkortelser:
            udvidet = re.sub(moenster, erstatning, udvidet, flags=re.IGNORECASE)
        if udvidet != kilde_syn and len(udvidet) >= 5:
            tilfoej_unikt_synonym(synonymer, udvidet)

    return synonymer


# =====================================================================
# DETTE ER PARSER-SEKTIONEN FOR SKSCOMPLETE.TXT + UNS-KOBLING
# =====================================================================

def parse_skscomplete_fil(
    fil_sti: Path,
    diagnose_praefikser: Tuple[str, ...] = ("D",)
) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    med_ontologi_SKS: Dict[str, Dict] = {}
    med_ontologi_ATC: Dict[str, Dict] = {}

    with open(fil_sti, mode="r", encoding="cp1252", errors="replace") as f:
        for line in f:
            if len(line) < 48:
                continue

            rec_art = line[0:3].strip()
            sks_kode = line[3:23].strip()
            dato_til = line[39:47].strip()
            kode_tekst = line[47:167].strip()

            if dato_til not in AKTIVE_DATO_KODER or not kode_tekst:
                continue

            if rec_art == "dia" and sks_kode.startswith(diagnose_praefikser):
                concept_id = f"SKS:{sks_kode}"
                med_ontologi_SKS[concept_id] = {
                    "navn": kode_tekst,
                    "kilde": "med_ontologi_SKS",
                    "synonymer": generer_praecise_sks_synonymer(kode_tekst)
                }

            elif rec_art == "med" and sks_kode.startswith("M") and len(sks_kode) >= 4:
                atc_kode = sks_kode[1:]
                concept_id = f"ATC:{atc_kode}"
                med_ontologi_ATC[concept_id] = {
                    "navn": kode_tekst,
                    "kilde": "med_ontologi_ATC",
                    "synonymer": generer_praecise_sks_synonymer(kode_tekst)
                }

    kobl_uns_underkoder_med_hovedkode(med_ontologi_SKS)
    return med_ontologi_SKS, med_ontologi_ATC


def kobl_uns_underkoder_med_hovedkode(med_ontologi_SKS: Dict[str, Dict]) -> None:
    for concept_id, info in list(med_ontologi_SKS.items()):
        raa_kode = concept_id.replace("SKS:", "")
        if len(raa_kode) == 5 and raa_kode.endswith("9") and info["navn"].endswith("UNS"):
            foraelder_id = f"SKS:{raa_kode[:4]}"
            if foraelder_id in med_ontologi_SKS:
                for syn in info["synonymer"]:
                    if not syn.endswith("UNS"):
                        tilfoej_unikt_synonym(med_ontologi_SKS[foraelder_id]["synonymer"], syn)
                for foraelder_syn in med_ontologi_SKS[foraelder_id]["synonymer"]:
                    if not foraelder_syn.endswith("UNS"):
                        tilfoej_unikt_synonym(info["synonymer"], foraelder_syn)


# =====================================================================
# DETTE ER DEN KORRIGEREDE PARSER FOR LMS12.TXT OG LMS01.TXT
# =====================================================================

def berig_atc_med_lms_filer(
    lms12_sti: Path,
    lms01_sti: Path,
    med_ontologi_ATC: Dict[str, Dict]
) -> None:
    if lms12_sti.exists():
        with open(lms12_sti, mode="r", encoding="cp865", errors="replace") as f:
            for line in f:
                if len(line) < 9:
                    continue
                if line[0] == "Q":
                    continue

                atc_kode = line[1:8].strip()
                stof_tekst = line[8:].strip()
                if not re.match(r"^[A-Z]\d{2}[A-Z0-9]{0,4}$", atc_kode) or not stof_tekst:
                    continue

                concept_id = f"ATC:{atc_kode}"
                if concept_id not in med_ontologi_ATC:
                    med_ontologi_ATC[concept_id] = {
                        "navn": stof_tekst,
                        "kilde": "med_ontologi_ATC",
                        "synonymer": [stof_tekst]
                    }
                else:
                    tilfoej_unikt_synonym(med_ontologi_ATC[concept_id]["synonymer"], stof_tekst)

    if not lms01_sti.exists():
        return

    with open(lms01_sti, mode="r", encoding="cp865", errors="replace") as f:
        for line in f:
            if len(line) < 146:
                continue

            if line[138] == "Q":
                continue

            atc_kode = line[139:146].strip()
            if not re.match(r"^[A-Z]\d{2}[A-Z]{2}\d{2}$", atc_kode):
                continue

            raa_handelsnavn = line[29:59].strip()
            if not raa_handelsnavn or " Vet" in raa_handelsnavn or raa_handelsnavn.startswith("Alk "):
                continue

            uden_producent = re.sub(r'\s*"[^"]+"', "", raa_handelsnavn).strip()
            basis_navn = re.split(
                r"\s+\d+|\s+Penfill|\s+FlexPen|\s+InnoLet|\s+Turbuhaler|\s+Diskus|"
                r"\s+Retard|\s+Depot|\s+Uno|\s+Mite|\s+Forte|\s+Junior|\s+Smelt|\s+Zapp|"
                r"\s+Comp|\s+Plus|\s+Novum|,",
                uden_producent,
                flags=re.IGNORECASE
            )[0].strip()

            concept_id = f"ATC:{atc_kode}"
            if concept_id not in med_ontologi_ATC:
                med_ontologi_ATC[concept_id] = {
                    "navn": basis_navn or uden_producent,
                    "kilde": "med_ontologi_ATC",
                    "synonymer": []
                }

            if len(basis_navn) >= 3:
                tilfoej_unikt_synonym(med_ontologi_ATC[concept_id]["synonymer"], basis_navn)
            if len(uden_producent) >= 3 and uden_producent != basis_navn:
                tilfoej_unikt_synonym(med_ontologi_ATC[concept_id]["synonymer"], uden_producent)


# =====================================================================
# DETTE ER PARSER-SEKTIONEN FOR DANSK SNOMED CT (SNOCOMPLETE)
# =====================================================================

def parse_snocomplete_fil(
    snocomplete_fil_sti: Path,
    tilladte_sno_kapitler: Tuple[str, ...] = ("S", "F", "M")
) -> Dict[str, Dict]:
    med_ontologi_SNOMED: Dict[str, Dict] = {}
    if not snocomplete_fil_sti.exists():
        return med_ontologi_SNOMED

    with open(snocomplete_fil_sti, mode="r", encoding="cp1252", errors="replace") as f:
        for line in f:
            if len(line) < 48:
                continue
            rec_art = line[0:3].strip()
            sno_kode = line[3:23].strip()
            dato_til = line[39:47].strip()
            kode_tekst = line[47:167].strip()

            if rec_art != "sno" or dato_til not in AKTIVE_DATO_KODER:
                continue
            if not sno_kode.startswith(tilladte_sno_kapitler) or len(kode_tekst) < 4:
                continue
            if kode_tekst.endswith("%") or "polyp" in kode_tekst.lower() or "resektionsrand" in kode_tekst.lower():
                continue

            concept_id = f"SNOMED:{sno_kode}"
            med_ontologi_SNOMED[concept_id] = {
                "navn": kode_tekst,
                "kilde": "med_ontologi_SNOMED",
                "synonymer": generer_praecise_sks_synonymer(kode_tekst)
            }

    return med_ontologi_SNOMED


# =====================================================================
# DETTE ER HOVEDSEKTIONEN DER BYGGER OG GEMMER DEN RENSEDE ONTOLOGI
# =====================================================================

if __name__ == "__main__":
    sks_sti = ONTOLOGI_MAPPE / "SKScomplete.txt"
    sno_sti = ONTOLOGI_MAPPE / "SNOcomplete.txt"

    sks_dict, atc_dict = parse_skscomplete_fil(fil_sti=sks_sti, diagnose_praefikser=("D",))

    berig_atc_med_lms_filer(
        lms12_sti=ONTOLOGI_MAPPE / "lms12.txt",
        lms01_sti=ONTOLOGI_MAPPE / "lms01.txt",
        med_ontologi_ATC=atc_dict
    )

    snomed_dict = parse_snocomplete_fil(snocomplete_fil_sti=sno_sti)

    samlet_ontologi = {**sks_dict, **atc_dict, **snomed_dict}

    for concept_id, ekstra_synonymer in KLINISK_DIABETES_SYNONYM_SUPPLEMENT.items():
        if concept_id in samlet_ontologi:
            for syn in ekstra_synonymer:
                tilfoej_unikt_synonym(samlet_ontologi[concept_id]["synonymer"], syn)
        else:
            kilde = "med_ontologi_SKS" if concept_id.startswith("SKS:") else "med_ontologi_ATC"
            samlet_ontologi[concept_id] = {
                "navn": ekstra_synonymer[0],
                "kilde": kilde,
                "synonymer": list(ekstra_synonymer)
            }

    total_synonymer = sum(len(v["synonymer"]) for v in samlet_ontologi.values())

    output_json_sti = ONTOLOGI_MAPPE / "dansk_med_ontologi.json"
    with open(output_json_sti, mode="w", encoding="utf-8") as out_f:
        json.dump(samlet_ontologi, out_f, ensure_ascii=False, indent=2)

    print(f"SKS diagnoser indlæst: {len(sks_dict)}")
    print(f"ATC lægemidler indlæst: {len(atc_dict)}")
    print(f"SNOMED koncepter indlæst: {len(snomed_dict)}")
    print(f"Samlet antal koncepter: {len(samlet_ontologi)} | Samlet antal synonymer: {total_synonymer}")

    print("\nEKSEMPLER PÅ RENSEDE SKS- OG ATC-KONCEPTER:")
    for test_id in ["SKS:DB86", "SKS:DC910", "SKS:DE10", "SKS:DH360", "SKS:DN189", "ATC:A10BA02", "ATC:A10AB05"]:
        if test_id in samlet_ontologi:
            print(f"  {test_id:12} ({samlet_ontologi[test_id]['navn']}): {samlet_ontologi[test_id]['synonymer']}")