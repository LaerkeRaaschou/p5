import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple, Set, Optional, Any
import numpy as np
import faiss
import spacy
from sentence_transformers import SentenceTransformer


# =====================================================================
# DETTE ER STI- OG DATASTRUKTUR-SEKTIONEN FOR MODULE 1B
# =====================================================================

SCRIPT_MAPPE = Path(__file__).resolve().parent
PROJEKT_ROD = SCRIPT_MAPPE.parent
ONTOLOGI_MAPPE = SCRIPT_MAPPE / "ontologi_data"


@dataclass
class NormaliseretEntitet:
    concept_id: str
    kanonisk_navn: str
    matched_span: str
    ontologi_kilde: str
    assertion: str
    confidence: float
    konsultations_dato: Optional[str] = None
    note_id: Optional[str] = None


# =====================================================================
# DETTE ER STOPORDS- OG KLINISK FILTER-SEKTIONEN TIL STAGE 2 (FAISS)
# =====================================================================

IKKE_KLINISKE_STOPORD: Set[str] = {
    "årig", "årige", "kvinde", "mand", "gift", "ugift", "samlevende", "enke",
    "fraskilt", "arbejder", "selvstændig", "tømrermester", "pensionist",
    "studerende", "siden", "sidst", "varighed", "møder", "planlagt",
    "årskontrol", "kontrol", "konsultation", "egen", "læge", "ambulatorium",
    "tidligere", "fortsat", "uændret", "aktuelt", "dagligt", "uge", "uger",
    "måned", "måneder", "år", "timer", "dage", "aftale", "telefonisk",
    "henvist", "henvises", "opfølgning", "status", "vurdering", "samtale",
    "patient", "patienten", "pt", "angiver", "oplyser", "fortæller",
    "ingen", "intet", "normal", "normale", "pæn", "pæne", "velbefindende",
    "velreguleret", " udløser", "anvender", "bruger", "skiftet", "opstartet"
}

KLINISKE_MORFEMER: Tuple[str, ...] = (
    "diabet", "glyk", "insulin", "retin", "nefr", "neur", "hyper", "hypo",
    "erytem", "absces", "infekt", "inflam", "dermat", "eksem", "sår", "ulcus",
    "ødem", " smert", "kløe", "kløende", " udslæt", "svamp", "candid", "balanit",
    "artros", "gigt", "iskæm", "infarkt", "angina", "apoplek", "hjert", "nyre",
    "lever", "thyreo", "stofskift", "kolesterol", "lipid", "albumin", "overvægt",
    "fedme", "adipos", "kvalme", "opkast", "diarr", "obstip", "svimmel", "træt",
    "føling", "blodtryk", "syn", "føle", "krampe", "parestes", "claudicatio"
)


def er_gyldig_stage2_kandidat(span_tekst: str) -> bool:
    ren = span_tekst.strip(" ,.;:()-–/")
    if len(ren) < 5:
        return False

    # Afvis spans med tal/årstal/doser i Stage 2 (tal skaber falske vektor-matches i E5)
    if re.search(r"\d", ren):
        return False

    ord_liste = [w.lower() for w in re.findall(r"[A-Za-zÆØÅæøå]+", ren)]
    if not ord_liste or len(ord_liste) > 4:
        return False

    # Afvis hvis span indeholder demografiske, sociale eller administrative stopord
    if any(w in IKKE_KLINISKE_STOPORD for w in ord_liste):
        return False

    # Kræv at mindst ét ord i kandidaten har et klinisk morfem/rod
    ren_lower = ren.lower()
    if not any(morf.strip() in ren_lower for morf in KLINISKE_MORFEMER):
        return False

    return True


def har_leksikalsk_forankring(span_tekst: str, koncept_navn: str, synonymer: List[str]) -> bool:
    span_ord = [w.lower() for w in re.findall(r"[A-Za-zÆØÅæøå]{4,}", span_tekst)]
    if not span_ord:
        return False

    alle_maal_ord = [
        w.lower()
        for tekst in ([koncept_navn] + synonymer)
        for w in re.findall(r"[A-Za-zÆØÅæøå]{4,}", tekst)
    ]

    for s_ord in span_ord:
        prefix = s_ord[:5] if len(s_ord) >= 5 else s_ord[:4]
        for m_ord in alle_maal_ord:
            if m_ord.startswith(prefix) or s_ord.startswith(m_ord[:5] if len(m_ord) >= 5 else m_ord[:4]):
                return True
    return False


# =====================================================================
# DETTE ER DANSK NEGATIONS- OG USIKKERHEDSDETEKTOR (CONTEXT / NEGEX)
# =====================================================================

NEGATIONS_UDTRYK = (
    "ingen tegn på", "ikke tegn på", "uden tegn på", "intet abnormt",
    "afkræftet", "udelukket", "benægter", "fravær af", "ingen ", "intet ",
    "ikke ", "uden ", "ej "
)

USIKKERHEDS_UDTRYK = (
    "mistanke om", "obs.", "obs ", "mulig ", "muligvis", "kan være",
    "overvejes", "udredes for", "spørgsmål om"
)


def bestem_assertion_status(kontekst_venstre: str, kontekst_hoejre: str) -> str:
    venstre_lower = kontekst_venstre.lower()
    hoejre_lower = kontekst_hoejre.lower()

    for u_term in USIKKERHEDS_UDTRYK:
        if u_term in venstre_lower:
            return "UNCERTAIN"

    for n_term in NEGATIONS_UDTRYK:
        if n_term in venstre_lower:
            if not any(men_ord in venstre_lower.split(n_term)[-1] for men_ord in ("men ", "dog ", "bortset fra")):
                return "NEGATED"

    if any(efter_neg in hoejre_lower[:25] for efter_neg in (" udelukket", " afkræftet", " ikke påvist")):
        return "NEGATED"

    return "AFFIRMED"


# =====================================================================
# DETTE ER HOVEDKLASSEN FOR MODULE 1B: HYBRID ONTOLOGI-LINKER
# =====================================================================

class DanskKliniskEntitetsLinker:
    def __init__(
        self,
        ontologi_json_sti: Path,
        embedding_model_navn: str = "intfloat/multilingual-e5-base",
        faiss_ligheds_graense: float = 0.90
    ):
        self.ontologi_json_sti = ontologi_json_sti
        self.faiss_ligheds_graense = faiss_ligheds_graense

        with open(ontologi_json_sti, mode="r", encoding="utf-8") as f:
            self.ontologi: Dict[str, Dict[str, Any]] = json.load(f)

        try:
            self.nlp = spacy.load("da_core_news_sm", disable=["ner"])
        except OSError:
            self.nlp = spacy.blank("da")
            self.nlp.add_pipe("sentencizer")

        self._byg_spacy_entity_ruler()

        self.encoder = SentenceTransformer(embedding_model_navn)
        self._initialiser_faiss_indeks()

    def _byg_spacy_entity_ruler(self) -> None:
        ruler = self.nlp.add_pipe("entity_ruler", config={"overwrite_ents": True})
        patterns = []

        for concept_id, data in self.ontologi.items():
            for syn in data.get("synonymer", []):
                syn_ren = syn.strip()
                if len(syn_ren) < 3:
                    continue
                if syn_ren.lower() in IKKE_KLINISKE_STOPORD:
                    continue
                patterns.append({
                    "label": data["kilde"],
                    "pattern": syn_ren.lower(),
                    "id": concept_id
                })

        ruler.add_patterns(patterns)

    def _initialiser_faiss_indeks(self) -> None:
        faiss_fil = ONTOLOGI_MAPPE / "ontologi_vektorer.faiss"
        meta_fil = ONTOLOGI_MAPPE / "ontologi_vektor_ids.json"

        if faiss_fil.exists() and meta_fil.exists():
            self.faiss_index = faiss.read_index(str(faiss_fil))
            with open(meta_fil, mode="r", encoding="utf-8") as f:
                self.vektor_concept_ids: List[str] = json.load(f)
            if self.faiss_index.ntotal == len(self.vektor_concept_ids):
                return

        self.vektor_concept_ids = []
        tekster_til_encoding: List[str] = []

        for concept_id, data in self.ontologi.items():
            self.vektor_concept_ids.append(concept_id)
            prim_tekst = data["synonymer"][0] if data.get("synonymer") else data["navn"]
            tekster_til_encoding.append(prim_tekst.lower())

        vektorer = self.encoder.encode(
            tekster_til_encoding,
            batch_size=128,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        vektorer_np = np.asarray(vektorer, dtype=np.float32)

        dim = vektorer_np.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(vektorer_np)

        faiss.write_index(self.faiss_index, str(faiss_fil))
        with open(meta_fil, mode="w", encoding="utf-8") as f:
            json.dump(self.vektor_concept_ids, f, ensure_ascii=False)

    def _udtraek_ugatede_kandidat_spans(
        self,
        doc: spacy.tokens.Doc,
        laaste_tegn_intervaller: List[Tuple[int, int]]
    ) -> List[Tuple[str, int, int]]:
        kandidater: List[Tuple[str, int, int]] = []
        set_tekster: Set[str] = set()

        def overlapper_laast_interval(start_c: int, end_c: int) -> bool:
            for l_start, l_end in laaste_tegn_intervaller:
                if start_c < l_end and end_c > l_start:
                    return True
            return False

        for sent in doc.sents:
            tokens = [t for t in sent if not t.is_punct and not t.is_space]
            for n in (3, 2, 1):
                for i in range(len(tokens) - n + 1):
                    sub_tokens = tokens[i : i + n]
                    start_char = sub_tokens[0].idx
                    end_char = sub_tokens[-1].idx + len(sub_tokens[-1].text)

                    if overlapper_laast_interval(start_char, end_char):
                        continue

                    span_tekst = doc.text[start_char:end_char].strip()
                    span_lower = span_tekst.lower()
                    if span_lower in set_tekster:
                        continue

                    if er_gyldig_stage2_kandidat(span_tekst):
                        set_tekster.add(span_lower)
                        kandidater.append((span_tekst, start_char, end_char))

        return kandidater

    def normaliser_klinisk_notat(
        self,
        notat_tekst: str,
        konsultations_dato: Optional[str] = None,
        note_id: Optional[str] = None
    ) -> List[NormaliseretEntitet]:
        doc = self.nlp(notat_tekst)
        fundne_entiteter: List[NormaliseretEntitet] = []
        laaste_intervaller: List[Tuple[int, int]] = []

        # -----------------------------------------------------------------
        # STAGE 1: Eksakt & Synonym Opslag via spaCy EntityRuler (Score 1.0)
        # -----------------------------------------------------------------
        for ent in doc.ents:
            concept_id = ent.ent_id_
            if not concept_id or concept_id not in self.ontologi:
                continue

            ont_info = self.ontologi[concept_id]
            venstre_kontekst = notat_tekst[max(0, ent.start_char - 55) : ent.start_char]
            hoejre_kontekst = notat_tekst[ent.end_char : min(len(notat_tekst), ent.end_char + 35)]
            assertion = bestem_assertion_status(venstre_kontekst, hoejre_kontekst)

            fundne_entiteter.append(
                NormaliseretEntitet(
                    concept_id=concept_id,
                    kanonisk_navn=ont_info["navn"],
                    matched_span=ent.text,
                    ontologi_kilde=ont_info["kilde"],
                    assertion=assertion,
                    confidence=1.0,
                    konsultations_dato=konsultations_dato,
                    note_id=note_id
                )
            )
            laaste_intervaller.append((ent.start_char, ent.end_char))

        # -----------------------------------------------------------------
        # STAGE 2: Semantisk FAISS Vektor-Opslag (Kun kliniske rest-spans)
        # -----------------------------------------------------------------
        kandidat_spans = self._udtraek_ugatede_kandidat_spans(doc, laaste_intervaller)
        if kandidat_spans:
            kandidat_tekster = [k[0].lower() for k in kandidat_spans]
            kandidat_vektorer = self.encoder.encode(
                kandidat_tekster,
                batch_size=64,
                show_progress_bar=False,
                normalize_embeddings=True
            )
            kandidat_vektorer_np = np.asarray(kandidat_vektorer, dtype=np.float32)
            scores, indices = self.faiss_index.search(kandidat_vektorer_np, k=1)

            for idx, (span_tekst, s_char, e_char) in enumerate(kandidat_spans):
                score = float(scores[idx][0])
                vektor_idx = int(indices[idx][0])

                if score < self.faiss_ligheds_graense or vektor_idx < 0:
                    continue

                if any(s_char < l_end and e_char > l_start for l_start, l_end in laaste_intervaller):
                    continue

                concept_id = self.vektor_concept_ids[vektor_idx]
                if concept_id.startswith(("ATC:", "SKS:DZ", "SKS:DT")):
                    continue

                ont_info = self.ontologi[concept_id]
                if not har_leksikalsk_forankring(
                    span_tekst,
                    ont_info["navn"],
                    ont_info.get("synonymer", [])
                ):
                    continue

                venstre_kontekst = notat_tekst[max(0, s_char - 55) : s_char]
                hoejre_kontekst = notat_tekst[e_char : min(len(notat_tekst), e_char + 35)]
                assertion = bestem_assertion_status(venstre_kontekst, hoejre_kontekst)

                fundne_entiteter.append(
                    NormaliseretEntitet(
                        concept_id=concept_id,
                        kanonisk_navn=ont_info["navn"],
                        matched_span=span_tekst,
                        ontologi_kilde=ont_info["kilde"],
                        assertion=assertion,
                        confidence=round(score, 4),
                        konsultations_dato=konsultations_dato,
                        note_id=note_id
                    )
                )
                laaste_intervaller.append((s_char, e_char))

        return fundne_entiteter

    def behandl_patient_journal(self, patient_data: Dict[str, Any]) -> List[NormaliseretEntitet]:
        alle_patient_entiteter: List[NormaliseretEntitet] = []
        notater = patient_data.get("notes", patient_data.get("clinical_notes", []))

        for note in notater:
            tekst = note.get("text", note.get("note_text", ""))
            dato = note.get("date", note.get("consultation_date"))
            note_id = note.get("note_id")
            if not tekst:
                continue

            entiteter = self.normaliser_klinisk_notat(
                notat_tekst=tekst,
                konsultations_dato=dato,
                note_id=note_id
            )
            alle_patient_entiteter.extend(entiteter)

        return alle_patient_entiteter


# =====================================================================
# DETTE ER TEST-SEKTIONEN PÅ PATIENTDATA FRA PROJEKTET
# =====================================================================

if __name__ == "__main__":
    ontologi_sti = ONTOLOGI_MAPPE / "dansk_med_ontologi.json"
    linker = DanskKliniskEntitetsLinker(ontologi_json_sti=ontologi_sti)

    test_jsonl = PROJEKT_ROD / "examples_T1D_T2D_patients.jsonl"
    if not test_jsonl.exists():
        test_jsonl = PROJEKT_ROD / "patients.jsonl"

    with open(test_jsonl, mode="r", encoding="utf-8") as f:
        for line_num, line in enumerate(f):
            if line_num >= 2:
                break
            patient = json.loads(line)
            p_id = patient.get("patient_id", f"Patient_{line_num}")
            d_type = patient.get("diabetes_type", "Ukendt")

            entiteter = linker.behandl_patient_journal(patient)
            print(f"\nPatient {p_id} ({d_type}) - {len(entiteter)} entiteter fundet:")
            for e in entiteter[:15]:
                print(
                    f"  ({e.concept_id!r}, {e.assertion!r}, {e.konsultations_dato!r}, {e.note_id!r}) | "
                    f"{e.matched_span!r} -> {e.kanonisk_navn} ({e.confidence})"
                )