from pathlib import Path
from gensim.models import Word2Vec
from dataset import read_conll

def main():
    print("Extracting sentences from train.conll...")
    sentences = []
    for words, _ in read_conll(Path("out/train.conll")):
        sentences.append([w.lower() for w in words])

    print(f"Training Word2Vec on {len(sentences)} posts...")
    w2v = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=1,
        workers=4,
        epochs=30,
        seed=42
    )

    out_path = Path("out/cadec_w2v.model")
    w2v.save(str(out_path))
    print(f"Saved custom Word2Vec model -> {out_path}")

if __name__ == "__main__":
    main()