from transformers import GPT2Config, AutoModelForCausalLM, AutoTokenizer

# Modellname auf Hugging Face (in deinem Fall der Pfad zum Modell)
config = GPT2Config(
    vocab_size=50257,
    n_positions=1024,
    n_ctx=1024,
    n_embd=768,
    n_layer=12,
    n_head=12,
)

# Modell und Tokenizer herunterladen
model = AutoModelForCausalLM.from_pretrained('sdobson/nanochat', config=config)
tokenizer = AutoTokenizer.from_pretrained('sdobson/nanochat')

# Speichern des Modells und Tokenizers im angegebenen Verzeichnis
model.save_pretrained("~/.cache/nanochat/base_checkpoints/d20")
tokenizer.save_pretrained("~/.cache/nanochat/base_checkpoints/d20")
