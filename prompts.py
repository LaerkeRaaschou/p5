

#Placeholders are written as $name, and are filled in by rag.py

# One retrieved guideline chunk, as it appears inside the prompt
EXCERPT = """[$chunk_id]
$chunk_text

"""

# Assessment of one extracted item against the retrieved guideline chunks
CHECK_ITEM = """Du er et støtteværktøj, ikke en beslutningstager.
Vurder om følgende element fra journalen stemmer overens med retningslinjerne.
Brug KUN de givne uddrag. Hvis uddragene ikke dækker elementet, svar "ikke_dækket".

Element: $kind = $name
Start: $start | Stop: $stop | Årsag til stop: $reason_stop

Uddrag fra retningslinjer:
$excerpts
Svar som JSON:
{"vurdering": "i_overensstemmelse" | "afvigelse" | "ikke_dækket",
  "begrundelse": "...",
  "kilder": ["chunk-id", ...]}"""