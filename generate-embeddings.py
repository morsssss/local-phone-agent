import re
import json
import numpy as np
from pathlib import Path
from mlx_embeddings.utils import load

MAX_WORDS = 300

def split_long(header, body):
    """Split a section body into paragraph-sized chunks, each prefixed with the header."""
    paras = [p.strip() for p in body.split('\n\n') if p.strip()]
    chunks, current, count = [], [], 0
    for para in paras:
        words = len(para.split())
        if count + words > MAX_WORDS and current:
            chunks.append(f"{header}\n\n" + '\n\n'.join(current))
            current, count = [], 0
        current.append(para)
        count += words
    if current:
        chunks.append(f"{header}\n\n" + '\n\n'.join(current))
    return chunks

# Load and clean document
text = Path("info/aetna.md").read_text()
text = re.sub(r'AL HCOC\s+\d+\s+\d+\s+FL', '', text)   # strip page artifacts
text = re.sub(r'\n{3,}', '\n\n', text)                 # collapse blank lines

# Chunk by headers
chunks = []
current_header, current_body = '', ''

for line in text.split('\n'):
    if line.startswith('#'):
        if current_body.strip():
            chunks.extend(split_long(current_header, current_body.strip()))
        current_header, current_body = line, ''
    else:
        current_body += line + '\n'

if current_body.strip():
    chunks.extend(split_long(current_header, current_body.strip()))

chunks = [c for c in chunks if len(c.split()) >= 15]
print(f"Chunked into {len(chunks)} pieces")

# Embed
model, tokenizer = load("mlx-community/all-MiniLM-L6-v2-8bit")

embeddings = []
batch_size = 32
for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]
    inputs = tokenizer.batch_encode_plus(
        batch, return_tensors="mlx", padding=True, truncation=True, max_length=256
    )
    out = model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
    embeddings.append(np.array(out.text_embeds))
    print(f"  embedded {min(i + batch_size, len(chunks))}/{len(chunks)}")

embeddings = np.vstack(embeddings)

# Save
Path("server/chunks.json").write_text(json.dumps(chunks))
np.save("server/embeddings.npy", embeddings)
print(f"Saved {len(chunks)} chunks and embeddings to server/")
