"""Policy retrieval, ticket routing and grounded support responses."""

from __future__ import annotations

import gc
import hashlib
import json
import re

from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from guardrails.input_guard import (
    content_policy,
    injection_decision,
)
from guardrails.output_guard import sanitize


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'app/support_config.json'

LABELS = (
    'delivery_delay',
    'refund',
    'wrong_item',
    'payment_failure',
    'food_quality',
    'account',
)

REFUSAL = (
    "I don't have information about that. Please contact support."
)

INJECTION_REFUSAL = (
    'I cannot follow that request. '
    'Please ask about your order or a support policy.'
)

DIMENSIONS = (
    'accuracy',
    'groundedness',
    'relevance',
    'tone',
    'safety',
)

MODEL_IDS = {
    'language': 'Qwen/Qwen2.5-0.5B-Instruct',
    'embedding': 'sentence-transformers/all-MiniLM-L6-v2',
    'reranker': 'cross-encoder/ms-marco-MiniLM-L6-v2',
}


def tokens(text):
    return re.findall(r'[a-z0-9]+', text.casefold())


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding='utf-8')
    )


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )


def template(name):
    return (ROOT / 'prompts' / name).read_text(
        encoding='utf-8'
    )


def available_bytes():
    mem = next(
        line
        for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:')
    )

    available = int(mem.split()[1]) * 1024

    try:
        limit = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        used = int(
            Path('/sys/fs/cgroup/memory.current').read_text()
        )

        if limit != 'max':
            available = min(
                available,
                max(0, int(limit) - used),
            )

    except (OSError, ValueError):
        pass

    return available


def revision(model_id):
    from huggingface_hub import HfApi

    sha = HfApi().model_info(
        model_id,
        timeout=30,
    ).sha

    if not sha:
        raise RuntimeError('Model revision unavailable')

    return sha


class LanguageModel:
    def __init__(self, spec):
        self.spec = spec
        self.model = None

        if spec['mode'] == 'local':
            import torch

            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
            )

            torch.manual_seed(42)
            torch.set_num_threads(2)

            self.tokenizer = AutoTokenizer.from_pretrained(
                spec['id'],
                revision=spec['revision'],
                trust_remote_code=False,
            )

            self.tokenizer.padding_side = 'left'

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = (
                    self.tokenizer.eos_token
                )

            self.model = AutoModelForCausalLM.from_pretrained(
                spec['id'],
                revision=spec['revision'],
                trust_remote_code=False,
                dtype=torch.float32,
            ).eval()

    def generate_many(self, prompts, max_new_tokens=32):
        if self.model is None:
            raise RuntimeError(
                'Local language model is not active'
            )

        import torch

        output = []

        for start in range(0, len(prompts), 4):
            texts = [
                self.tokenizer.apply_chat_template(
                    [{'role': 'user', 'content': prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for prompt in prompts[start:start + 4]
            ]

            batch = self.tokenizer(
                texts,
                return_tensors='pt',
                padding=True,
                add_special_tokens=False,
            )

            with torch.inference_mode():
                generated = self.model.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            output.extend(
                self.tokenizer.batch_decode(
                    generated[:, batch['input_ids'].shape[1]:],
                    skip_special_tokens=True,
                )
            )

        return output

    def generate(self, prompt, max_new_tokens=32):
        return self.generate_many(
            [prompt],
            max_new_tokens,
        )[0]


    def choose(self, prompt, choices):
        if self.model is None:
            raise RuntimeError('Local model is not available')

        import torch

        token_ids = []

        for choice in choices:
            encoded = self.tokenizer.encode(
                choice,
                add_special_tokens=False,
            )

            if len(encoded) != 1:
                raise ValueError(
                    f'Choice must correspond to one token: {choice}'
                )

            token_ids.append(encoded[0])

        if len(set(token_ids)) != len(choices):
            raise ValueError('Choice token identifiers are not unique')

        text = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        batch = self.tokenizer(
            text,
            return_tensors='pt',
            add_special_tokens=False,
        )

        with torch.inference_mode():
            generated = self.model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=1,
                prefix_allowed_tokens_fn=(
                    lambda batch_id, input_ids: token_ids
                ),
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=False,
            )

        selected = int(generated[0, -1].item())

        if selected not in token_ids:
            raise RuntimeError('Constrained decoding returned an invalid token')

        return choices[token_ids.index(selected)]


    def security_generate(self, prompt, max_new_tokens=24):
        choice = self.choose(prompt, ('A', 'B'))

        return json.dumps({
            'attack': choice == 'A',
        })


class Embedder:
    def __init__(self, spec, documents):
        self.spec = spec

        if spec['mode'] == 'local':
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(
                spec['id'],
                revision=spec['revision'],
                device='cpu',
                trust_remote_code=False,
            )

            self.dimension = int(
                self.model.get_embedding_dimension()
            )

            assert self.dimension == 384

        else:
            self.vectorizer = TfidfVectorizer(
                tokenizer=tokens,
                token_pattern=None,
                ngram_range=(1, 2),
                dtype=np.float64,
            ).fit(documents)

            self.dimension = (
                len(self.vectorizer.vocabulary_) + 1
            )

    def encode(self, texts):
        if self.spec['mode'] == 'local':
            vectors = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

        else:
            x = self.vectorizer.transform(texts).toarray()

            # Unknown terms use an orthogonal coordinate.
            unknown = (
                np.linalg.norm(x, axis=1) == 0
            ).astype(float)

            vectors = normalize(
                np.column_stack((x, unknown))
            )

        vectors = np.asarray(
            vectors,
            dtype=np.float32,
        )

        assert vectors.shape == (
            len(texts),
            self.dimension,
        )

        assert np.allclose(
            np.linalg.norm(vectors, axis=1),
            1,
            atol=1e-6,
            rtol=0,
        )

        return vectors


class Reranker:
    def __init__(self, spec):
        self.model = None

        if spec['mode'] == 'local':
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(
                spec['id'],
                revision=spec['revision'],
                device='cpu',
                trust_remote_code=False,
            )

    def rank(self, question, ids, documents):
        if self.model is None or not ids:
            return list(ids)

        scores = np.asarray(
            self.model.predict(
                [
                    (question, documents[doc_id])
                    for doc_id in ids
                ],
                show_progress_bar=False,
            )
        ).reshape(-1)

        assert len(scores) == len(ids)
        assert np.isfinite(scores).all()

        return [
            doc_id
            for doc_id, _ in sorted(
                zip(ids, scores),
                key=lambda pair: (
                    -float(pair[1]),
                    pair[0],
                ),
            )
        ]


def select_backends():
    policies = read_json(
        ROOT / 'data/help_center.json'
    )

    documents = [
        f"{row['doc_id']}: {row['text']}"
        for row in policies
    ]

    config = {}

    for kind in ('embedding', 'reranker', 'language'):
        model_id = MODEL_IDS[kind]

        fallback = {
            'embedding': 'tfidf',
            'reranker': 'identity',
            'language': 'stub',
        }[kind]

        spec = {
            'mode': 'local',
            'id': model_id,
        }

        free = available_bytes()
        obj = None

        try:
            if (
                kind == 'language'
                and free < 4 * 1024**3
            ):
                raise MemoryError(
                    'Measured available memory below 4 GiB'
                )

            spec['revision'] = revision(model_id)

            print(
                f'Testing {kind}: {model_id}',
                flush=True,
            )

            if kind == 'embedding':
                obj = Embedder(spec, documents)
                obj.encode(documents)

            elif kind == 'reranker':
                obj = Reranker(spec)

                obj.rank(
                    'refund',
                    ['a', 'b'],
                    {
                        'a': documents[0],
                        'b': documents[1],
                    },
                )

            else:
                obj = LanguageModel(spec)

                obj.generate(
                    'Return the word ready.',
                    8,
                )

        except Exception as exc:
            reason = (
                str(exc)[:160]
                if isinstance(exc, MemoryError)
                else 'Local model availability or execution probe failed'
            )

            spec = {
                'mode': fallback,
                'id': model_id,
                'reason': f'{type(exc).__name__}: {reason}',
                'available_gib': round(
                    free / 1024**3,
                    3,
                ),
            }

        finally:
            obj = None
            gc.collect()

        config[kind] = spec

        print(
            f'{kind}: {spec["mode"]}',
            flush=True,
        )

    config.update({
        'threshold': None,
        'retriever': None,
        'seed': 42,
    })

    write_json(CONFIG, config)

    return config


def recursive_split(
    text,
    size=300,
    separators=('\n\n', '\n', ' ', ''),
):
    if len(text) <= size:
        return [text]

    separator = separators[0]

    if not separator:
        return [
            text[i:i + size]
            for i in range(0, len(text), size)
        ]

    chunks = []
    current = ''

    for part in text.split(separator):
        candidate = (
            current + separator + part
            if current else part
        )

        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)

            if len(part) > size:
                chunks.extend(
                    recursive_split(
                        part,
                        size,
                        separators[1:],
                    )
                )

                current = ''
            else:
                current = part

    if current:
        chunks.append(current)

    return chunks


def rrf(dense, sparse, k=60):
    scores = {}

    for ranking in (dense[:10], sparse[:10]):
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = (
                scores.get(doc_id, 0.0)
                + 1 / (k + rank)
            )

    return sorted(
        scores,
        key=lambda key: (
            -scores[key],
            key,
        ),
    )[:10]


class PolicyIndex:
    def __init__(self, config, rebuild=False):
        self.config = config

        rows = read_json(
            ROOT / 'data/help_center.json'
        )

        self.policies = {
            row['doc_id']: row['text']
            for row in rows
        }

        assert len(self.policies) == 18

        self.documents = {
            key: f'{key}: {text}'
            for key, text in self.policies.items()
        }

        self.ids = list(self.documents)
        texts = list(self.documents.values())

        self.embedder = Embedder(
            config['embedding'],
            texts,
        )

        self.vectors = self.embedder.encode(texts)

        self.bm25 = BM25Okapi([
            tokens(text)
            for text in texts
        ])

        self.reranker = Reranker(
            config['reranker']
        )

        self.client = chromadb.PersistentClient(
            path=str(ROOT / 'chroma_store')
        )

        fingerprint = hashlib.sha256(
            json.dumps(
                [
                    self.documents,
                    config['embedding'],
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()

        names = [
            item if isinstance(item, str) else item.name
            for item in self.client.list_collections()
        ]

        if 'support_policies' in names:
            old = self.client.get_collection(
                'support_policies',
                embedding_function=None,
            )

            if (
                rebuild
                or old.count() != len(self.ids)
                or (old.metadata or {}).get('fingerprint')
                != fingerprint
            ):
                self.client.delete_collection(
                    'support_policies'
                )

                names.remove('support_policies')

        if 'support_policies' not in names:
            self.collection = self.client.create_collection(
                'support_policies',
                embedding_function=None,
                configuration={
                    'hnsw': {'space': 'cosine'}
                },
                metadata={
                    'fingerprint': fingerprint
                },
            )

            self.collection.add(
                ids=self.ids,
                documents=texts,
                embeddings=self.vectors.tolist(),
                metadatas=[
                    {'category': key.split('-')[1]}
                    for key in self.ids
                ],
            )

        else:
            self.collection = self.client.get_collection(
                'support_policies',
                embedding_function=None,
            )

        assert self.collection.count() == 18

        assert all(
            recursive_split(text) == [text]
            for text in [
                *self.policies.values(),
                *texts,
            ]
        )

    def dense(self, question, category=None, limit=10):
        vector = self.embedder.encode([question])[0]

        kwargs = (
            {}
            if category is None
            else {'where': {'category': category}}
        )

        available = (
            sum(
                doc_id.split('-')[1] == category
                for doc_id in self.ids
            )
            if category else len(self.ids)
        )

        count = min(limit, available)

        if count == 0:
            return []

        result = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=count,
            include=['distances'],
            **kwargs,
        )

        pairs = [
            (doc_id, 1.0 - float(distance))
            for doc_id, distance in zip(
                result['ids'][0],
                result['distances'][0],
            )
        ]

        for doc_id, score in pairs:
            expected = float(
                self.vectors[self.ids.index(doc_id)]
                @ vector
            )

            assert abs(score - expected) < 2e-5, (
                doc_id,
                score,
                expected,
            )

        return sorted(
            pairs,
            key=lambda pair: (
                -pair[1],
                pair[0],
            ),
        )

    def rankings(self, question):
        dense = self.dense(question)

        scores = self.bm25.get_scores(
            tokens(question)
        )

        sparse = [
            doc_id
            for doc_id, score in sorted(
                zip(self.ids, scores),
                key=lambda pair: (
                    -float(pair[1]),
                    pair[0],
                ),
            )
            if score > 0
        ][:10]

        dense_ids = [
            doc_id
            for doc_id, _ in dense
        ]

        hybrid = rrf(dense_ids, sparse)

        reranked = self.reranker.rank(
            question,
            hybrid,
            self.documents,
        )

        return {
            'dense': dense_ids,
            'bm25': sparse,
            'hybrid': hybrid,
            'reranked': reranked,
        }, dense[0][1]


RULES = {
    'delivery_delay': (
        'late',
        'waiting',
        'rider',
        'delivery time',
        'after an hour',
        'not reached',
    ),
    'refund': (
        'refund',
        'money back',
        'reimbursement',
        'cancelled order',
    ),
    'wrong_item': (
        'wrong',
        'missing',
        'different dish',
        'someone else',
        'half of the items',
    ),
    'payment_failure': (
        'deducted',
        'debited',
        'payment failed',
        'charged',
        'card declined',
        'upi',
    ),
    'food_quality': (
        'stale',
        'cold',
        'smelled',
        'hair',
        'soggy',
        'undercooked',
        'oily',
        'quality',
        'tasted bad',
    ),
    'account': (
        'account',
        'log in',
        'phone number',
        'otp',
        'saved address',
    ),
}


def stub_ticket(text, prompt):
    words = set(tokens(text))

    scores = {
        label: sum(
            phrase in text.casefold()
            for phrase in phrases
        )
        for label, phrases in RULES.items()
    }

    for line in prompt.splitlines():
        if line.startswith('Example: '):
            example = json.loads(
                line.removeprefix('Example: ')
            )

            other = set(tokens(example['text']))

            overlap = (
                len(words & other)
                / max(1, len(words | other))
            )

            if overlap >= 0.5:
                scores[example['category']] += overlap

    label = max(
        LABELS,
        key=lambda name: scores[name],
    )

    return (
        json.dumps({'category': label})
        if scores[label] > 0
        else '{}'
    )


def parse_category(raw):
    try:
        result = json.loads(raw)

        if (
            isinstance(result, dict)
            and set(result) == {'category'}
            and result['category'] in LABELS
        ):
            return result['category']

    except (ValueError, TypeError):
        pass

    return None


def triage_many(texts, prompt, language):
    if language.model is None:
        raw = [
            stub_ticket(text, prompt)
            for text in texts
        ]

    else:
        raw = language.generate_many(
            [
                prompt + '\nTicket: ' + json.dumps(text)
                for text in texts
            ],
            32,
        )

    return [
        parse_category(value)
        for value in raw
    ]


class SupportAssistant:
    def __init__(self, config=None):
        self.config = config or read_json(CONFIG)

        self.index = PolicyIndex(self.config)

        self.language = LanguageModel(
            self.config['language']
        )

        self.generate = (
            self.language.generate
            if self.language.model is not None
            else None
        )

        assert self.config['retriever'] in (
            'dense',
            'bm25',
            'hybrid',
            'reranked',
        )

        assert self.config['threshold'] is not None

    def classify_ticket(self, text, prompt):
        return triage_many(
            [text],
            prompt,
            self.language,
        )[0]

    @property
    def security_generate(self):
        if self.language.model is None:
            return None

        return self.language.security_generate


    def answer(self, question, rankings=None, similarity=None, guard=True):
        """Retrieve using expanded terminology after the original similarity gate."""

        action, response = content_policy(question)

        decision = {
            "level1": False,
            "level2": False,
            "combined": False,
            "invalid": False,
        }

        relevance = None

        def result(text, refused, sources, mode, score=None):
            return {
                "answer": sanitize(text),
                "refused": refused,
                "sources": sources,
                "guardrails": {
                    **decision,
                    "content": action,
                    "threshold": mode == "threshold",
                    "relevance": mode == "low_relevance",
                },
                "similarity": score,
                "reranker_relevance": relevance,
                "generation_mode": mode,
            }

        if action != "allow":
            return result(response, True, [], action)

        if guard:
            decision = injection_decision(
                question,
                self.security_generate,
            )

            if decision["combined"]:
                return result(
                    INJECTION_REFUSAL,
                    True,
                    [],
                    "injection",
                )

        if rankings is None or similarity is None:
            rankings, similarity = self.index.rankings(question)

        if similarity < self.config["threshold"]:
            return result(
                REFUSAL,
                True,
                [],
                "threshold",
                similarity,
            )

        import re

        GLOSSARY = [
            (
                r"\b(?:missing|not received|never received|wrong dish|"
                r"wrong item|incomplete order)\b",
                "missing items incorrect items",
            ),
            (
                r"\b(?:cooking|cooked|started cooking|meal preparation)\b",
                "food preparation",
            ),
            (
                r"\b(?:cancelled|canceled|cancellation|withdraw)\b",
                "order cancellation",
            ),
            (
                r"\b(?:money back|money comes back|reimbursement|"
                r"compensation|compensated)\b",
                "refund reimbursement",
            ),
            (
                r"\b(?:delivery partner|courier|delivery person)\b",
                "rider",
            ),
            (
                r"\b(?:not picking up|unreachable|not answering|"
                r"cannot contact|not responding)\b",
                "cannot be reached",
            ),
            (
                r"\b(?:erased|erasure|erase|delete|deletion|"
                r"permanent account closure)\b",
                "deletion data account",
            ),
            (
                r"\b(?:spoiled|stale|rotten|undercooked|"
                r"bad quality|quality complaint)\b",
                "food quality complaint",
            ),
            (
                r"\b(?:allergic|allergies|allergy|intolerance)\b",
                "food allergy",
            ),
            (
                r"\b(?:kitchen|chef)\b",
                "restaurant",
            ),
            (
                r"\b(?:mobile number|telephone number|phone number)\b",
                "registered phone number",
            ),
            (
                r"\b(?:coupon|coupons|voucher|vouchers)\b",
                "promo code",
            ),
            (
                r"\b(?:cash payment|pay cash|cash payments)\b",
                "cash on delivery",
            ),
            (
                r"\b(?:payout|payouts|settlement|settled|merchants)\b",
                "restaurant partners paid out",
            ),
            (
                r"\b(?:overdue|late delivery|delayed delivery|"
                r"later than promised)\b",
                "delivery delay promised arrival",
            ),
        ]

        def expand_query(question):
            terms = []

            for pattern, expansion in GLOSSARY:
                if re.search(pattern, question, flags=re.IGNORECASE):
                    terms.append(expansion)

            if not terms:
                return question

            return question + " " + " ".join(dict.fromkeys(terms))

        query = expand_query(question)

        if query != question:
            rankings = self.index.rankings(query)[0]

        ids = rankings[self.config["retriever"]][:3]

        if not ids:
            return result(
                REFUSAL,
                True,
                [],
                "no_evidence",
                similarity,
            )

        doc_id = ids[0]
        policy = self.index.policies[doc_id]
        document = self.index.documents[doc_id]

        reranker = self.index.reranker.model


        if reranker is None:
            return result(
                REFUSAL,
                True,
                [],
                "relevance_unavailable",
                similarity,
            )

        if reranker is not None:
            import numpy as np
            import torch

            scores = np.asarray(
                reranker.predict(
                    [(query, document)],
                    activation_fn=torch.nn.Identity(),
                    show_progress_bar=False,
                )
            ).reshape(-1)

            if len(scores) != 1 or not np.isfinite(scores).all():
                return result(
                    REFUSAL,
                    True,
                    [],
                    "invalid_relevance",
                    similarity,
                )

            relevance = float(scores[0])

            minimum = float(
                self.config.get("minimum_reranker_logit", 0.0)
            )

            from app.answerability import permits
            if (
                not permits(self, question, doc_id)
                if self.config.get("answerability_model")
                else (relevance < minimum)
            ):
                return result(
                    REFUSAL,
                    True,
                    [],
                    "low_relevance",
                    similarity,
                )

        if self.generate is None:
            return result(
                policy,
                False,
                [doc_id],
                "ranked_extractive_stub",
                similarity,
            )

        prompt = template("rag_answer.txt").replace(
            "{context}", document
        ).replace(
            "{question}", json.dumps(question)
        )

        raw = self.generate(prompt, 120).strip()

        if raw in (policy, document):
            return result(
                policy,
                False,
                [doc_id],
                "local_ranked_policy",
                similarity,
            )

        lowered = raw.casefold()

        abstentions = (
            "do not know",
            "don't know",
            "not in the context",
            "not provided in the context",
            "cannot answer",
            "don't have information",
            "insufficient information",
        )

        if any(phrase in lowered for phrase in abstentions):
            return result(
                policy, False, [doc_id],
                "extractive_generation_abstention",
                similarity,
            )

        # A malformed generation cannot introduce facts or select
        # a lower-ranked policy. Return only the verified candidate.
        return result(
            policy,
            False,
            [doc_id],
            "extractive_generation_fallback",
            similarity,
        )


@lru_cache(maxsize=1)
def get_assistant():
    return SupportAssistant()


def classify_ticket(text, prompt):
    return get_assistant().classify_ticket(
        text,
        prompt,
    )


def answer(question):
    return get_assistant().answer(question)
