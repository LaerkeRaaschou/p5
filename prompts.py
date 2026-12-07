

#Placeholders are written as $name, and are filled in by rag.py

# One retrieved guideline chunk, as it appears inside the prompt
EXCERPT = """[$chunk_id]
$chunk_text

"""

# Assessment of one extracted item against the retrieved guideline chunks
CHECK_NOTE = """Du er et støtteværktøj for læger. Sammenhold patientens aktuelle behandling og HbA1c 
med uddragene fra retningslinjerne.

Aktuel behandling:
$treatment

HbA1c (mmol/mol): $hba1c

Uddrag fra retningslinjer:
$excerpts

Vælg én vurdering:
- i_overensstemmelse: behandlingen stemmer overens med uddragene.
- afvigelse: behandlingen afviger fra uddragene.
- ikke_dækket: uddragene dækker ikke behandlingen.
- mangler_data: oplysninger, som er nødvendige for vurderingen, fx HbA1c, mangler. Angiv i begrundelsen, hvad der mangler.

Svar kun med JSON i dette format:
{"vurdering": "i_overensstemmelse" | "afvigelse" | "ikke_dækket" | "mangler_data", "begrundelse": "...", "kilder": ["chunk_id", ...]}
"""