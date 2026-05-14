"""
================================================================
🧠 AI SPAM DETECTOR — NEURAL EDITION
================================================================
Архитектура:
  • 2-кабатты Нейрондык жели (Hidden Layer + Output Layer)
  • TF-IDF + N-grams векторизация
  • 8 Hand-crafted features
  • Backpropagation training
  • Online learning
іске косу:
    streamlit run spam_detector.py
================================================================
"""

import streamlit as st
import math
import re
import random
import time
from collections import Counter

# ================================================================
# DATASET
# ================================================================
INITIAL_DATASET = [
    ("Утыс утып алдыныз 1 миллион тенге сильтемеге басыныз ШУГЫЛ", 1),
    ("Тегин iPhone 15 алыныз тек бугин шектеули усыныс асыгыныз", 1),
    ("Сиз 5000 долларга женимпаз болдыныз казир тиркелиниз!!!", 1),
    ("Несие 0 пайызбен кужатсыз бирден картага тез арыз калдырыныз", 1),
    ("Жана онлайн казино 200% бонус тегин айналдыру бугин гана", 1),
    ("Уйде отырып ай сайын 500000 тенге табыныз тегин курс", 1),
    ("ШУГЫЛ банк картаныз бугатталды малиметтеринизди растаныз", 1),
    ("Женилдик 90% тек бугин бренд тауарлар шектеули тапсырыс", 1),
    ("Сиздин посылканыз кутуде толем жасап ала аласыз сильтеме", 1),
    ("Криптовалюта инвестициясы кепилдендирилген пайда кунине 10%", 1),
    ("Промокод бойынша 100% бонус тиркелип утыс ойынына катысыныз", 1),
    ("Жумыстан босату хабарламасы кужатты жуктеп алыныз казир", 1),
    ("Лотерея женимпазы атандыныз 100000$ алу ушин басыныз", 1),
    ("ТЕГИН подписка премиум аккаунт бугин гана шектеули", 1),
    ("Сиздин аккаунтыныз бугатталады паролди жанартыныз казир", 1),
    ("Жана forex стратегия кунине 50% пайда кепилдик беремиз", 1),
    ("Виагра жонелтеми ушин 70% женилдик курия жеткизу", 1),
    ("Тегин мобильди байланыс жылдык бугин гана активация", 1),
    ("Салем ертен сагат 10да жиналыс болады катысуга тырыс", 0),
    ("Анашым кешке уйге келемин базардан нан алып кел", 0),
    ("Курстык жумысты жиберип жатырмын карап шыгып пикир", 0),
    ("Кайырлы кун есеп беруди жума кунге дейин аяктап", 0),
    ("Бугинги дариске катыса алмаймын ауырып калдым конспект", 0),
    ("Туган кунинмен дос бакытты бол денсаулык тилеймин", 0),
    ("Жаналыкты карап шыктым оте кызык рахмет жибергенине", 0),
    ("Ертен футболга барамыз ба сагат 7де стадионда кездесейик", 0),
    ("Китапты кайтаруды умытпа китапханага бугин апарамын", 0),
    ("Емтиханга дайындалу керек бирге окысак деймин", 0),
    ("Жобаны тапсырдык бастык риза болды командага рахмет", 0),
    ("Кеше корген фильм маган унады сен де кара деймин", 0),
    ("Жексенби биз ауылга барамыз кездейик кайтканда", 0),
    ("Конференцияга шакыру жибердим карасан жауап жазып", 0),
    ("Бугин кешке кафеде кездесейик сагат 6да достарды шакырамын", 0),
    ("Жана презентацияны дайындап жатырмын комек керек болуы мумкин", 0),
    ("Окытушы жана тапсырманы жариялады дедлайн жаксы", 0),
    ("Анашым дениниз калай бугин телефон шалармын", 0),
]

SPAM_KEYWORDS = {
    'tegin', 'утыс', 'утып', 'бонус', 'кепилдик', 'сильтеме', 'басыныз',
    'женилдик', 'промокод', 'миллион', 'доллар', 'шугыл', 'тез',
    'асыгыныз', 'бугин', 'тек', 'шектеули', 'кепилдендирилген', 'пайда',
    'женимпаз', 'казино', 'лотерея', 'криптовалюта', 'forex',
    'несие', 'тиркелиниз', 'жуктеп', 'активация', 'бугатталды'
}


def tokenize(text):
    text = text.lower()
    tokens = re.findall(r'[a-zа-яёәіңғүұқөһ0-9]+', text)
    return [t for t in tokens if len(t) > 1]


def get_ngrams(tokens, n=2):
    return [' '.join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def extract_features(text):
    """8 hand-crafted features."""
    f = []
    caps = sum(1 for c in text if c.isupper())
    total = sum(1 for c in text if c.isalpha())
    f.append(min((caps/total if total>0 else 0)*2, 1.0))
    f.append(min(text.count('!')/3.0, 1.0))
    digits = sum(1 for c in text if c.isdigit())
    f.append(min((digits/len(text) if text else 0)*5, 1.0))
    f.append(1.0 if re.search(r'http|www|\.com|\.kz|\.ru|сильтеме', text.lower()) else 0.0)
    f.append(min(len(re.findall(r'\$|%|тенге|доллар', text.lower()))/2.0, 1.0))
    words = text.lower().split()
    sp_cnt = sum(1 for w in words if w in SPAM_KEYWORDS)
    f.append(min((sp_cnt/len(words) if words else 0)*2, 1.0))
    f.append(1.0 if len(text) < 20 or len(text) > 200 else 0.3)
    f.append(min(text.count('?')/3.0, 1.0))
    return f


FEATURE_NAMES = ['CAPS', 'EXCLAIM!', 'DIGITS', 'URLS', 'MONEY', 'KEYWORDS', 'LENGTH', 'QUESTIONS']


def build_vocab(dataset):
    counter = Counter()
    for text, _ in dataset:
        tokens = tokenize(text)
        counter.update(tokens)
        counter.update(get_ngrams(tokens, 2))
    return {w: i for i, w in enumerate(sorted(counter.keys()))}


def compute_idf(dataset, vocab):
    N = len(dataset)
    df = [0] * len(vocab)
    for text, _ in dataset:
        toks = set(tokenize(text)) | set(get_ngrams(tokenize(text), 2))
        for t in toks:
            if t in vocab:
                df[vocab[t]] += 1
    return [math.log((N+1)/(d+1))+1 for d in df]


def vectorize(text, vocab, idf):
    toks = tokenize(text)
    grams = toks + get_ngrams(toks, 2)
    tf = [0.0] * len(vocab)
    cnt = Counter(grams)
    total = len(grams) if grams else 1
    for t, c in cnt.items():
        if t in vocab:
            tf[vocab[t]] = c / total
    tfidf = [tf[i]*idf[i] for i in range(len(vocab))]
    return tfidf + extract_features(text)


class NeuralNetwork:
    def __init__(self, n_input, n_hidden=16, lr=0.15):
        random.seed(42)
        sh = math.sqrt(2.0/n_input)
        so = math.sqrt(2.0/n_hidden)
        self.W1 = [[random.gauss(0, sh) for _ in range(n_input)] for _ in range(n_hidden)]
        self.b1 = [0.0]*n_hidden
        self.W2 = [random.gauss(0, so) for _ in range(n_hidden)]
        self.b2 = 0.0
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.lr = lr
        self.loss_history = []

    @staticmethod
    def sigmoid(z):
        if z < -500: return 0.0
        if z > 500: return 1.0
        return 1.0/(1.0+math.exp(-z))

    @staticmethod
    def relu(z): return max(0.0, z)

    @staticmethod
    def relu_d(z): return 1.0 if z > 0 else 0.0

    def forward(self, x):
        z1, a1 = [], []
        for j in range(self.n_hidden):
            s = self.b1[j]
            for i in range(self.n_input):
                s += self.W1[j][i]*x[i]
            z1.append(s)
            a1.append(self.relu(s))
        z2 = self.b2
        for j in range(self.n_hidden):
            z2 += self.W2[j]*a1[j]
        return self.sigmoid(z2), a1, z1

    def predict_proba(self, x):
        out, _, _ = self.forward(x)
        return out

    def train(self, X, y, epochs=200):
        history = []
        for ep in range(epochs):
            tl = 0.0
            idx = list(range(len(X)))
            random.shuffle(idx)
            for i in idx:
                a2, a1, z1 = self.forward(X[i])
                p = max(min(a2, 0.9999), 0.0001)
                tl += -(y[i]*math.log(p) + (1-y[i])*math.log(1-p))
                dz2 = a2 - y[i]
                for j in range(self.n_hidden):
                    self.W2[j] -= self.lr*dz2*a1[j]
                self.b2 -= self.lr*dz2
                for j in range(self.n_hidden):
                    dz1 = dz2*self.W2[j]*self.relu_d(z1[j])
                    for k in range(self.n_input):
                        self.W1[j][k] -= self.lr*dz1*X[i][k]
                    self.b1[j] -= self.lr*dz1
            history.append(tl/len(X))
        self.loss_history = history


# ================================================================
# STREAMLIT — УЛЬТРА ПРЕМИУМ UI
# ================================================================
st.set_page_config(page_title="Neural Spam Detector", page_icon="🧠", layout="wide")

# ===== УЛЬТРА CSS =====
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

* { font-family: 'Space Grotesk', -apple-system, sans-serif !important; }

.stApp {
    background:
        radial-gradient(circle at 20% 0%, rgba(99, 102, 241, 0.15) 0%, transparent 50%),
        radial-gradient(circle at 80% 100%, rgba(236, 72, 153, 0.15) 0%, transparent 50%),
        linear-gradient(180deg, #0a0e27 0%, #0f1235 100%);
    min-height: 100vh;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem !important; padding-bottom: 3rem; max-width: 1400px; }

/* ===== HERO ===== */
.hero {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 35%, #ec4899 70%, #f59e0b 100%);
    padding: 48px 40px;
    border-radius: 24px;
    margin-bottom: 28px;
    box-shadow:
        0 30px 60px -15px rgba(99, 102, 241, 0.5),
        0 0 100px rgba(236, 72, 153, 0.3),
        inset 0 1px 0 rgba(255,255,255,0.2);
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.1);
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(255,255,255,0.15) 0%, transparent 50%);
    animation: float 8s ease-in-out infinite;
}
.hero::after {
    content: '';
    position: absolute;
    top: 0; right: 0;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(255,255,255,0.2) 0%, transparent 60%);
    filter: blur(40px);
}
@keyframes float {
    0%, 100% { transform: translate(0, 0) rotate(0deg); }
    50% { transform: translate(20px, -20px) rotate(180deg); }
}
.hero h1 {
    color: white;
    font-size: 48px;
    font-weight: 700;
    margin: 0;
    letter-spacing: -1.5px;
    text-shadow: 0 4px 20px rgba(0,0,0,0.3);
    position: relative;
    z-index: 1;
}
.hero-subtitle {
    color: rgba(255,255,255,0.95);
    font-size: 18px;
    margin-top: 12px;
    font-weight: 500;
    position: relative;
    z-index: 1;
}
.hero-badges {
    display: flex;
    gap: 8px;
    margin-top: 20px;
    flex-wrap: wrap;
    position: relative;
    z-index: 1;
}
.badge {
    background: rgba(255,255,255,0.18);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    color: white;
    padding: 8px 16px;
    border-radius: 100px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid rgba(255,255,255,0.3);
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    transition: all 0.3s;
}
.badge:hover { transform: translateY(-2px); background: rgba(255,255,255,0.25); }

/* ===== CARDS ===== */
.glass-card {
    background: rgba(30, 41, 59, 0.5);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 20px;
    padding: 24px;
    margin: 16px 0;
    box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    transition: all 0.3s;
}
.glass-card:hover {
    border-color: rgba(99, 102, 241, 0.4);
    box-shadow: 0 12px 40px rgba(99, 102, 241, 0.15);
}

.section-title {
    color: #f1f5f9;
    font-size: 20px;
    font-weight: 700;
    margin: 28px 0 16px 0;
    display: flex;
    align-items: center;
    gap: 12px;
    letter-spacing: -0.5px;
}
.section-icon {
    width: 40px;
    height: 40px;
    background: linear-gradient(135deg, #6366f1, #ec4899);
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    box-shadow: 0 8px 16px rgba(99, 102, 241, 0.3);
}

/* ===== RESULTS ===== */
.result-spam {
    background: linear-gradient(135deg, #dc2626 0%, #991b1b 50%, #7f1d1d 100%);
    color: white;
    padding: 40px 32px;
    border-radius: 20px;
    text-align: center;
    margin: 20px 0;
    box-shadow:
        0 30px 60px -15px rgba(220, 38, 38, 0.6),
        0 0 80px rgba(239, 68, 68, 0.3),
        inset 0 1px 0 rgba(255,255,255,0.2);
    border: 1px solid rgba(255,255,255,0.1);
    position: relative;
    overflow: hidden;
    animation: shake 0.6s ease-in-out;
}
.result-spam::before {
    content: '⚠️';
    position: absolute;
    top: -20px; right: -20px;
    font-size: 200px;
    opacity: 0.08;
    transform: rotate(-15deg);
}
@keyframes shake {
    0%, 100% { transform: translateX(0); }
    25% { transform: translateX(-8px); }
    75% { transform: translateX(8px); }
}
.result-ham {
    background: linear-gradient(135deg, #059669 0%, #047857 50%, #065f46 100%);
    color: white;
    padding: 40px 32px;
    border-radius: 20px;
    text-align: center;
    margin: 20px 0;
    box-shadow:
        0 30px 60px -15px rgba(5, 150, 105, 0.6),
        0 0 80px rgba(16, 185, 129, 0.3),
        inset 0 1px 0 rgba(255,255,255,0.2);
    border: 1px solid rgba(255,255,255,0.1);
    position: relative;
    overflow: hidden;
    animation: pop 0.5s ease-out;
}
.result-ham::before {
    content: '✓';
    position: absolute;
    top: -40px; right: -20px;
    font-size: 240px;
    opacity: 0.08;
    font-weight: 900;
}
@keyframes pop {
    0% { transform: scale(0.9); opacity: 0; }
    100% { transform: scale(1); opacity: 1; }
}
.result-spam h2, .result-ham h2 {
    font-size: 38px;
    margin: 0;
    font-weight: 800;
    letter-spacing: -1px;
    text-shadow: 0 4px 12px rgba(0,0,0,0.3);
    position: relative;
    z-index: 1;
}
.result-spam p, .result-ham p {
    font-size: 16px;
    opacity: 0.95;
    margin-top: 12px;
    font-weight: 500;
    position: relative;
    z-index: 1;
}

/* ===== GAUGE ===== */
.gauge-wrapper {
    background: rgba(15, 23, 42, 0.6);
    padding: 24px;
    border-radius: 16px;
    margin: 20px 0;
    border: 1px solid rgba(99, 102, 241, 0.2);
}
.gauge-label {
    color: #cbd5e1;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 14px;
    font-weight: 600;
}
.gauge-bar {
    background: linear-gradient(90deg, rgba(16,185,129,0.1) 0%, rgba(245,158,11,0.1) 50%, rgba(239,68,68,0.1) 100%);
    border-radius: 100px;
    height: 40px;
    overflow: hidden;
    position: relative;
    border: 1px solid rgba(99, 102, 241, 0.3);
    box-shadow: inset 0 2px 8px rgba(0,0,0,0.4);
}
.gauge-fill {
    height: 100%;
    background: linear-gradient(90deg, #10b981 0%, #f59e0b 50%, #ef4444 100%);
    transition: width 1.2s cubic-bezier(0.4, 0, 0.2, 1);
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 20px;
    color: white;
    font-weight: 800;
    font-size: 16px;
    font-family: 'JetBrains Mono', monospace !important;
    box-shadow: 0 0 20px currentColor;
    position: relative;
}
.gauge-fill::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
    animation: shimmer 2s infinite;
}
@keyframes shimmer {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
}
.gauge-labels-row {
    display: flex;
    justify-content: space-between;
    margin-top: 10px;
    font-size: 10px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
}

/* ===== STAT CARDS ===== */
.stat-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(51, 65, 85, 0.6) 100%);
    backdrop-filter: blur(20px);
    padding: 20px;
    border-radius: 16px;
    border: 1px solid rgba(99, 102, 241, 0.2);
    text-align: center;
    height: 100%;
    transition: all 0.3s;
    position: relative;
    overflow: hidden;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #6366f1, #ec4899);
}
.stat-card:hover {
    transform: translateY(-4px);
    border-color: rgba(99, 102, 241, 0.5);
    box-shadow: 0 12px 32px rgba(99, 102, 241, 0.25);
}
.stat-label {
    font-size: 10px;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
    font-weight: 700;
}
.stat-value {
    font-size: 32px;
    font-weight: 800;
    color: #f1f5f9;
    font-family: 'JetBrains Mono', monospace !important;
    letter-spacing: -1px;
    background: linear-gradient(135deg, #6366f1, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ===== WORD CHIPS ===== */
.word-chip {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    padding: 12px 16px;
    margin: 4px;
    border-radius: 12px;
    font-size: 13px;
    font-weight: 600;
    transition: all 0.3s;
    border: 1px solid;
    min-width: 90px;
}
.word-chip.spam {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(220, 38, 38, 0.1));
    border-color: rgba(239, 68, 68, 0.4);
    color: #fca5a5;
    box-shadow: 0 4px 12px rgba(239, 68, 68, 0.15);
}
.word-chip.ham {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(5, 150, 105, 0.1));
    border-color: rgba(16, 185, 129, 0.4);
    color: #6ee7b7;
    box-shadow: 0 4px 12px rgba(16, 185, 129, 0.15);
}
.word-chip:hover {
    transform: translateY(-3px) scale(1.05);
}

/* ===== FEATURE METER ===== */
.feature-meter {
    background: rgba(15, 23, 42, 0.5);
    padding: 14px 18px;
    border-radius: 12px;
    margin: 8px 0;
    border: 1px solid rgba(99, 102, 241, 0.15);
    transition: all 0.3s;
}
.feature-meter:hover {
    border-color: rgba(99, 102, 241, 0.4);
    background: rgba(15, 23, 42, 0.7);
}
.feature-header {
    display: flex;
    justify-content: space-between;
    margin-bottom: 8px;
}
.feature-name {
    font-size: 11px;
    color: #cbd5e1;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 700;
}
.feature-value {
    font-size: 12px;
    color: #a78bfa;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700;
}
.feature-bar {
    background: rgba(15, 23, 42, 0.8);
    height: 8px;
    border-radius: 100px;
    overflow: hidden;
    box-shadow: inset 0 1px 2px rgba(0,0,0,0.3);
}
.feature-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
    transition: width 1s cubic-bezier(0.4, 0, 0.2, 1);
    border-radius: 100px;
    box-shadow: 0 0 12px rgba(139, 92, 246, 0.5);
}

/* ===== NN VIZ ===== */
.nn-architecture {
    background:
        linear-gradient(135deg, rgba(99, 102, 241, 0.1), rgba(236, 72, 153, 0.1)),
        rgba(15, 23, 42, 0.6);
    padding: 24px;
    border-radius: 16px;
    border: 1px solid rgba(99, 102, 241, 0.3);
    text-align: center;
    font-family: 'JetBrains Mono', monospace !important;
}
.nn-layer {
    padding: 12px;
    margin: 4px 0;
    border-radius: 10px;
    color: #f1f5f9;
    font-weight: 600;
    font-size: 13px;
}
.nn-layer.input { background: linear-gradient(135deg, rgba(16,185,129,0.3), rgba(5,150,105,0.2)); border: 1px solid rgba(16,185,129,0.4); }
.nn-layer.hidden { background: linear-gradient(135deg, rgba(139,92,246,0.3), rgba(99,102,241,0.2)); border: 1px solid rgba(139,92,246,0.4); }
.nn-layer.output { background: linear-gradient(135deg, rgba(236,72,153,0.3), rgba(190,24,93,0.2)); border: 1px solid rgba(236,72,153,0.4); }
.nn-arrow {
    color: #6366f1;
    font-size: 16px;
    margin: 4px 0;
    text-shadow: 0 0 8px rgba(99,102,241,0.6);
}

/* ===== INFO BOX ===== */
.info-bias {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(139, 92, 246, 0.1));
    border-left: 4px solid #8b5cf6;
    padding: 14px 18px;
    border-radius: 10px;
    margin: 12px 0;
    color: #e2e8f0;
    font-size: 13px;
}
.info-bias code {
    background: rgba(15, 23, 42, 0.6);
    padding: 2px 8px;
    border-radius: 4px;
    color: #a78bfa;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700;
}

/* ===== STREAMLIT OVERRIDES ===== */
.stButton > button {
    border-radius: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    border: none !important;
    padding: 12px 24px !important;
}
.stButton > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 12px 28px rgba(99, 102, 241, 0.4) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #ec4899 100%) !important;
    color: white !important;
    box-shadow: 0 8px 20px rgba(99, 102, 241, 0.4) !important;
}
.stButton > button[kind="secondary"] {
    background: rgba(30, 41, 59, 0.8) !important;
    color: #f1f5f9 !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
}

.stTextArea textarea {
    background: rgba(15, 23, 42, 0.6) !important;
    color: #f1f5f9 !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
    border-radius: 14px !important;
    font-size: 14px !important;
    padding: 14px !important;
    transition: all 0.3s !important;
}
.stTextArea textarea:focus {
    border-color: rgba(236, 72, 153, 0.5) !important;
    box-shadow: 0 0 0 3px rgba(236, 72, 153, 0.15) !important;
}

.stSelectbox > div > div {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(15, 23, 42, 0.6);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid rgba(99, 102, 241, 0.2);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: #94a3b8;
    padding: 10px 18px;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6366f1, #ec4899) !important;
    color: white !important;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
}

.streamlit-expanderHeader {
    background: rgba(30, 41, 59, 0.6) !important;
    border-radius: 12px !important;
    border: 1px solid rgba(99, 102, 241, 0.2) !important;
    color: #f1f5f9 !important;
    font-weight: 600 !important;
}

label { color: #cbd5e1 !important; font-weight: 600 !important; }

.stAlert {
    background: rgba(30, 41, 59, 0.6) !important;
    border-radius: 12px !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
}

/* Spinner */
.stSpinner > div { border-color: #6366f1 transparent transparent transparent !important; }

/* ===== TOP WEIGHTS ===== */
.weight-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 12px;
    margin: 4px 0;
    background: rgba(15, 23, 42, 0.4);
    border-radius: 8px;
    border-left: 3px solid;
    transition: all 0.2s;
}
.weight-row:hover { background: rgba(15, 23, 42, 0.7); transform: translateX(4px); }
.weight-row.spam { border-left-color: #ef4444; }
.weight-row.ham { border-left-color: #10b981; }
.weight-word { color: #f1f5f9; font-weight: 600; font-size: 13px; }
.weight-value {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 6px;
}
.weight-value.spam { background: rgba(239,68,68,0.2); color: #fca5a5; }
.weight-value.ham { background: rgba(16,185,129,0.2); color: #6ee7b7; }

/* Footer */
.app-footer {
    text-align: center;
    padding: 32px 20px;
    color: #64748b;
    font-size: 12px;
    margin-top: 40px;
    border-top: 1px solid rgba(99, 102, 241, 0.15);
}
</style>
""", unsafe_allow_html=True)

# ===== HERO =====
st.markdown("""
<div class="hero">
    <h1>🧠 Neural Spam Detector</h1>
    <div class="hero-subtitle">2-кабатты нейрондык жели · TF-IDF · N-grams · Backpropagation</div>
    <div class="hero-badges">
        <span class="badge">⚡ Neural Network</span>
        <span class="badge">📊 TF-IDF Vectors</span>
        <span class="badge">🎯 8 Smart Features</span>
        <span class="badge">🔄 Backpropagation</span>
        <span class="badge">🐍 Pure Python</span>
        <span class="badge">🎓 Online Learning</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ===== INIT =====
def init_model():
    with st.spinner("🧠 Нейрондык желини уйретуде..."):
        st.session_state.dataset = INITIAL_DATASET.copy()
        st.session_state.vocab = build_vocab(st.session_state.dataset)
        st.session_state.idf = compute_idf(st.session_state.dataset, st.session_state.vocab)
        X = [vectorize(t, st.session_state.vocab, st.session_state.idf) for t, _ in st.session_state.dataset]
        y = [l for _, l in st.session_state.dataset]
        st.session_state.model = NeuralNetwork(len(X[0]), n_hidden=16, lr=0.15)
        st.session_state.model.train(X, y, epochs=200)
        st.session_state.predictions = 0
        st.session_state.feedbacks = 0
        st.session_state.last_text = ""
        st.session_state.last_proba = None
        st.session_state.last_features = None


def retrain():
    with st.spinner("🔄 Желини кайта уйретуде..."):
        st.session_state.vocab = build_vocab(st.session_state.dataset)
        st.session_state.idf = compute_idf(st.session_state.dataset, st.session_state.vocab)
        X = [vectorize(t, st.session_state.vocab, st.session_state.idf) for t, _ in st.session_state.dataset]
        y = [l for _, l in st.session_state.dataset]
        st.session_state.model = NeuralNetwork(len(X[0]), n_hidden=16, lr=0.15)
        st.session_state.model.train(X, y, epochs=200)


if "initialized" not in st.session_state:
    init_model()
    st.session_state.initialized = True


# ===== LAYOUT =====
col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    st.markdown('<div class="section-title"><div class="section-icon">📨</div>Хатты талдау</div>', unsafe_allow_html=True)

    examples = {
        "— Мысал тандау —": "",
        "💰 Классикалык спам": "ШУГЫЛ!!! Сиз 1 МИЛЛИОН тенге утып алдыныз!!! Тегин iPhone 15 бугин гана сильтемеге басыныз",
        "🎁 Жасырын спам": "Кутпеген сыйлык сизди кутуде толем талап етилмейди тек тиркелип",
        "💌 Калыпты хат": "Салем дос ертен сабакка барамыз ба кешке кафеде кездесейик",
        "📚 Жумыс хаты": "Кайырлы кун есеп беруди жума кунге дейин аяктап жиберсениз дейин",
        "🤔 Куманди хат": "Жана курс ашылды 50% женилдик бар тек бугин асыгыныз",
    }
    choice = st.selectbox("Дайын мысалдар:", list(examples.keys()))

    text = st.text_area("Хат матини:", value=examples[choice], height=130,
                        placeholder="Хатты осы жерге жазыныз...")

    bc1, bc2 = st.columns([3, 1])
    with bc1:
        analyze = st.button("🔍 НЕЙРОНДЫК ТАЛДАУ", type="primary", use_container_width=True)
    with bc2:
        clear = st.button("🗑️ Тазалау", use_container_width=True)

    if clear:
        st.session_state.last_proba = None
        st.rerun()

    if analyze and text.strip():
        with st.spinner("🧠 Жели талдауда..."):
            time.sleep(0.4)
            vec = vectorize(text, st.session_state.vocab, st.session_state.idf)
            proba = st.session_state.model.predict_proba(vec)
            st.session_state.last_text = text
            st.session_state.last_proba = proba
            st.session_state.last_features = extract_features(text)
            st.session_state.predictions += 1

    if st.session_state.last_proba is not None:
        proba = st.session_state.last_proba
        is_spam = proba > 0.5
        pct = int(proba * 100)
        conf = max(pct, 100 - pct)

        if is_spam:
            st.markdown(f"""
            <div class="result-spam">
                <h2>🚨 СПАМ ТАБЫЛДЫ</h2>
                <p>Нейрондык желининг сенимдилиги: {conf}% · Спам ыктималдыгы: {pct}%</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-ham">
                <h2>✅ КАЛЫПТЫ ХАТ</h2>
                <p>Нейрондык желининг сенимдилиги: {conf}% · Спам ыктималдыгы: {pct}%</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="gauge-wrapper">
            <div class="gauge-label">📊 Спам ыктималдык метрі</div>
            <div class="gauge-bar">
                <div class="gauge-fill" style="width: {max(pct, 8)}%;">{pct}%</div>
            </div>
            <div class="gauge-labels-row">
                <span>● Калыпты</span>
                <span>Шек: 50%</span>
                <span>● Спам</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Features
        st.markdown('<div class="section-title"><div class="section-icon">🎯</div>Тексерилген белгилер</div>', unsafe_allow_html=True)

        if st.session_state.last_features:
            feat_html = ""
            for name, val in zip(FEATURE_NAMES, st.session_state.last_features):
                p = int(val * 100)
                feat_html += f"""
                <div class="feature-meter">
                    <div class="feature-header">
                        <span class="feature-name">{name}</span>
                        <span class="feature-value">{p}%</span>
                    </div>
                    <div class="feature-bar">
                        <div class="feature-bar-fill" style="width: {p}%;"></div>
                    </div>
                </div>
                """
            # 2 баған
            mid = len(FEATURE_NAMES) // 2
            fc1, fc2 = st.columns(2)
            with fc1:
                for name, val in zip(FEATURE_NAMES[:mid], st.session_state.last_features[:mid]):
                    p = int(val * 100)
                    st.markdown(f"""
                    <div class="feature-meter">
                        <div class="feature-header">
                            <span class="feature-name">{name}</span>
                            <span class="feature-value">{p}%</span>
                        </div>
                        <div class="feature-bar">
                            <div class="feature-bar-fill" style="width: {p}%;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            with fc2:
                for name, val in zip(FEATURE_NAMES[mid:], st.session_state.last_features[mid:]):
                    p = int(val * 100)
                    st.markdown(f"""
                    <div class="feature-meter">
                        <div class="feature-header">
                            <span class="feature-name">{name}</span>
                            <span class="feature-value">{p}%</span>
                        </div>
                        <div class="feature-bar">
                            <div class="feature-bar-fill" style="width: {p}%;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        # Influential words
        st.markdown('<div class="section-title"><div class="section-icon">🔬</div>Шешимге асер еткен создер</div>', unsafe_allow_html=True)

        toks = tokenize(st.session_state.last_text)
        grams = toks + get_ngrams(toks, 2)
        toks_in = [t for t in grams if t in st.session_state.vocab]

        if toks_in:
            infl = []
            for tok in set(toks_in):
                idx = st.session_state.vocab[tok]
                signed = sum(st.session_state.model.W1[j][idx] * st.session_state.model.W2[j]
                            for j in range(st.session_state.model.n_hidden))
                infl.append((tok, signed))
            infl.sort(key=lambda x: abs(x[1]), reverse=True)

            chips = '<div style="display: flex; flex-wrap: wrap; gap: 6px;">'
            for tok, w in infl[:12]:
                cls = "spam" if w > 0 else "ham"
                arrow = "→ спам" if w > 0 else "→ калыпты"
                chips += f'''
                <div class="word-chip {cls}">
                    <div style="font-weight: 800; font-size: 14px;">{tok}</div>
                    <div style="font-size: 10px; opacity: 0.7; margin-top: 2px;">{arrow}</div>
                    <div style="font-size: 11px; font-family: 'JetBrains Mono', monospace; margin-top: 2px;">{w:+.3f}</div>
                </div>
                '''
            chips += '</div>'
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.info("⚠️ Жана создер табылды. Кери байланыс берип уйретиниз!")

        # Online learning
        st.markdown('<div class="section-title"><div class="section-icon">🎓</div>Желини уйрету</div>', unsafe_allow_html=True)
        st.caption("Болжам дурыс болды ма? Туразетсениз — жели сол жерде уйренеди:")

        fb1, fb2 = st.columns(2)
        with fb1:
            if st.button("🚨 Бул СПАМ еди", use_container_width=True, key="fb_s"):
                st.session_state.dataset.append((st.session_state.last_text, 1))
                retrain()
                st.session_state.feedbacks += 1
                st.session_state.last_proba = None
                st.success("✅ Жели уйренди!")
                time.sleep(0.4)
                st.rerun()
        with fb2:
            if st.button("💌 Бул КАЛЫПТЫ еди", use_container_width=True, key="fb_h"):
                st.session_state.dataset.append((st.session_state.last_text, 0))
                retrain()
                st.session_state.feedbacks += 1
                st.session_state.last_proba = None
                st.success("✅ Жели уйренди!")
                time.sleep(0.4)
                st.rerun()


with col_right:
    st.markdown('<div class="section-title"><div class="section-icon">🧠</div>Желинин ишки куйи</div>', unsafe_allow_html=True)

    s1, s2 = st.columns(2)
    with s1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Vocab size</div>
            <div class="stat-value">{len(st.session_state.vocab)}</div>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Dataset</div>
            <div class="stat-value">{len(st.session_state.dataset)}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
    s3, s4 = st.columns(2)
    with s3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Predictions</div>
            <div class="stat-value">{st.session_state.predictions}</div>
        </div>
        """, unsafe_allow_html=True)
    with s4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Trainings</div>
            <div class="stat-value">{st.session_state.feedbacks}</div>
        </div>
        """, unsafe_allow_html=True)

    # Architecture
    st.markdown("##### 🏗️ Архитектура")
    n_in = len(st.session_state.vocab) + 8
    st.markdown(f"""
    <div class="nn-architecture">
        <div class="nn-layer input">📥 INPUT · {n_in} neurons<br><span style="font-size:10px;opacity:0.8;">TF-IDF + 8 features</span></div>
        <div class="nn-arrow">↓ ↓ ↓</div>
        <div class="nn-layer hidden">🧠 HIDDEN · {st.session_state.model.n_hidden} neurons<br><span style="font-size:10px;opacity:0.8;">ReLU activation</span></div>
        <div class="nn-arrow">↓ ↓ ↓</div>
        <div class="nn-layer output">📤 OUTPUT · 1 neuron<br><span style="font-size:10px;opacity:0.8;">Sigmoid → P(spam)</span></div>
    </div>
    """, unsafe_allow_html=True)

    # Loss curve
    if st.session_state.model.loss_history:
        st.markdown("##### 📉 Training Loss")
        st.line_chart({"Loss": st.session_state.model.loss_history}, height=160)
        fl = st.session_state.model.loss_history[-1]
        il = st.session_state.model.loss_history[0]
        imp = ((il - fl) / il * 100) if il > 0 else 0
        st.markdown(f"""
        <div class="info-bias">
            Final loss: <code>{fl:.4f}</code> · Жаксару: <code>{imp:.1f}%</code>
        </div>
        """, unsafe_allow_html=True)

    # Bias
    st.markdown(f"""
    <div class="info-bias">
        <strong>Output Bias (b₂):</strong> <code>{st.session_state.model.b2:+.4f}</code>
    </div>
    """, unsafe_allow_html=True)

    # Top weights
    st.markdown("##### ⚖️ Манызды создер")
    word_impact = {}
    for word, idx in st.session_state.vocab.items():
        signed = sum(st.session_state.model.W1[j][idx] * st.session_state.model.W2[j]
                    for j in range(st.session_state.model.n_hidden))
        word_impact[word] = signed

    sorted_w = sorted(word_impact.items(), key=lambda x: x[1], reverse=True)

    t1, t2 = st.tabs(["🚨 TOP SPAM", "💌 TOP КАЛЫПТЫ"])
    with t1:
        for word, w in sorted_w[:10]:
            st.markdown(f"""
            <div class="weight-row spam">
                <span class="weight-word">{word}</span>
                <span class="weight-value spam">{w:+.3f}</span>
            </div>
            """, unsafe_allow_html=True)
    with t2:
        for word, w in sorted_w[-10:][::-1]:
            st.markdown(f"""
            <div class="weight-row ham">
                <span class="weight-word">{word}</span>
                <span class="weight-value ham">{w:+.3f}</span>
            </div>
            """, unsafe_allow_html=True)

    with st.expander("📐 Математикалык негиз"):
        st.markdown("**Forward propagation:**")
        st.latex(r"z^{(1)} = W^{(1)} \cdot x + b^{(1)}")
        st.latex(r"a^{(1)} = \text{ReLU}(z^{(1)})")
        st.latex(r"\hat{y} = \sigma(W^{(2)} \cdot a^{(1)} + b^{(2)})")
        st.markdown("**Loss (Binary Cross-Entropy):**")
        st.latex(r"L = -[y \log\hat{y} + (1-y)\log(1-\hat{y})]")
        st.markdown("**TF-IDF:**")
        st.latex(r"\text{TF-IDF}(t) = \text{TF}(t) \cdot \log\frac{N+1}{df(t)+1}")

    st.markdown("---")
    if st.button("🔄 Reset network", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# Dataset
st.markdown("---")
with st.expander("📚 Толык окыту базасы"):
    spam = [t for t, l in st.session_state.dataset if l == 1]
    ham = [t for t, l in st.session_state.dataset if l == 0]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"### 🚨 SPAM ({len(spam)})")
        for i, t in enumerate(spam, 1):
            st.text(f"{i}. {t}")
    with c2:
        st.markdown(f"### 💌 HAM ({len(ham)})")
        for i, t in enumerate(ham, 1):
            st.text(f"{i}. {t}")

st.markdown("""
<div class="app-footer">
    🧠 Neural Spam Detector · Pure Python · Built with ❤️ for ML education
</div>
""", unsafe_allow_html=True)
