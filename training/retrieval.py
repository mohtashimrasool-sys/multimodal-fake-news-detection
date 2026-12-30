"""Train a research-only claim classifier and retrieve prior published checks."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'data' / 'retrieval'
sys.path.insert(0, str(ROOT / 'vendor'))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def split(name, seen):
    rows = []
    for line in (ROOT / (name + '.jsonl')).read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = re.sub(r'\W+', '', r['claim'].casefold())
        if key and key not in seen:
            rows.append(r)
            seen.add(key)
    return rows


class Retriever:
    def __init__(self):
        self.seen = set()
        self.rows = split('train', self.seen)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.x = self.vectorizer.fit_transform(r['claim'] for r in self.rows)
        self.model = LogisticRegression(max_iter=300, C=4)
        self.model.fit(self.x, [r['label'] for r in self.rows])

    def search(self, claims):
        x = self.vectorizer.transform(claims)
        probs = self.model.predict_proba(x)
        scores = (x @ self.x.T).toarray()
        ids = scores.argmax(1)
        similarity = scores.max(1)
        refs = [self.rows[i] for i in ids]
        # Never treat a related statement as verification of this exact claim.
        for i, ref in enumerate(refs):
            if similarity[i] >= .55:
                probs[i] *= .65
                probs[i, self.model.classes_ == ref['label']] += .35
        return probs, similarity, refs

    def evaluate(self):
        seen = self.seen.copy()
        result = {'train': len(self.rows)}
        for name in ['val', 'test']:
            rows = split(name, seen)
            correct = hits = 0
            for start in range(0, len(rows), 64):
                batch = rows[start:start+64]
                p, sim, _ = self.search([r['claim'] for r in batch])
                correct += int((self.model.classes_[p.argmax(1)] == [r['label'] for r in batch]).sum())
                hits += int((sim >= .55).sum())
            result[name] = dict(count=len(rows), correct=correct, matches=hits)
        return result


if __name__ == '__main__':
    engine = Retriever()
    print(engine.evaluate())
    if len(sys.argv) > 1:
        _, score, refs = engine.search([' '.join(sys.argv[1:])])
        print(refs[0] if score[0] >= .55 else 'No close match')
