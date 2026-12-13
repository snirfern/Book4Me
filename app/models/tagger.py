import os
import random

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModelForSeq2SeqLM as AutoModel, AutoTokenizer

from app.config import MODEL_CACHE_DIR
from app.models.base_model import BaseModel


class Tagger(BaseModel):
    """
    A model that reads a text and writes tags for it.

    How it works, in plain words:
      - You give it the name of a ready-made model from the Hugging Face
        website, for example Tagger("facebook/bart-base").
      - You show it many examples: a text, and the tags that belong to it.
        It learns from them (this is called training).
      - Then you give it a new text, and it writes tags for it.

    `prompt` is a sentence the text is put inside before the model reads it,
    for example "Write the tags of this book: {text}". Some models work
    better with such an instruction. The default, "{text}", gives the model
    the text as it is.

    What the model learned is saved in a folder (`model_dir`) and loaded from
    there next time, so the internet is not needed after the first run.
    """

    SEPARATOR = " | "       # the sign between tags in the text the model writes

    # Gets the model ready: from your folder if it is there, otherwise downloads it once.
    def __init__(self, model_name="facebook/bart-base", model_dir=None, prompt="{text}",
                 max_input=256, max_output=64):
        # A full path, so the trained model is saved in the same place whatever
        # folder the program is started from, here or in the cloud.
        self.model_dir = model_dir or str(
            MODEL_CACHE_DIR / f"{model_name.split('/')[-1]}-thema")
        self.prompt = prompt
        self.max_input = max_input
        self.max_output = max_output
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # A folder on its own is not enough: a save that stopped half way leaves
        # one behind with no model in it.
        if os.path.exists(os.path.join(self.model_dir, "config.json")):
            source, local = self.model_dir, True
        else:
            source = model_name
            local = isinstance(try_to_load_from_cache(model_name, "config.json"), str)

        # token=False: never send a saved login token. An old or expired one
        # makes the download fail with "Repository Not Found".
        self.tokenizer = AutoTokenizer.from_pretrained(
            source, local_files_only=local, token=False)
        self.model = AutoModel.from_pretrained(
            source, local_files_only=local, token=False
        ).to(self.device)

    # Puts a text inside the prompt sentence.
    def with_prompt(self, text):
        return self.prompt.format(text=text)

    # Teaches the model the examples. After each round it shows its mistakes on examples it was not taught from, then saves.
    def train(self, train_examples, validation_examples, epochs=3,
              batch_size=8, learning_rate=5e-5):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        train_examples = list(train_examples)

        for epoch in range(1, epochs + 1):
            self.model.train()
            random.shuffle(train_examples)
            total_loss, batches = 0.0, 0

            for start in range(0, len(train_examples), batch_size):
                loss = self.loss(train_examples[start:start + batch_size])
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                total_loss += loss.item()
                batches += 1
                done = min(start + batch_size, len(train_examples))
                print(f"\rEpoch {epoch}/{epochs}: {done / len(train_examples) * 100:5.1f}%",
                      end="", flush=True)

            print(f"\rEpoch {epoch}/{epochs}: train loss {total_loss / batches:.3f} | "
                  f"validation loss {self.validation_loss(validation_examples, batch_size):.3f}")

        self.save()

    # How many mistakes the model makes on a group of examples (lower is better).
    def loss(self, examples):
        texts = [self.with_prompt(text) for text, _ in examples]
        targets = [self.SEPARATOR.join(tags) for _, tags in examples]

        inputs = self.tokenizer(texts, max_length=self.max_input, truncation=True,
                                padding=True, return_tensors="pt")
        labels = self.tokenizer(text_target=targets, max_length=self.max_output,
                                truncation=True, padding=True, return_tensors="pt")["input_ids"]
        labels[labels == self.tokenizer.pad_token_id] = -100    # empty filler is not counted as a mistake

        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        return self.model(**inputs, labels=labels.to(self.device)).loss

    # The average mistakes on examples the model was not taught from.
    def validation_loss(self, examples, batch_size=8):
        if not examples:
            return float("nan")

        self.model.eval()
        total, batches = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(examples), batch_size):
                total += self.loss(examples[start:start + batch_size]).item()
                batches += 1
        return total / batches

    # Returns the tags the model writes for a text, as a list.
    def predict(self, text):
        self.model.eval()
        inputs = self.tokenizer(self.with_prompt(text), max_length=self.max_input,
                                truncation=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_length=self.max_output, num_beams=4)

        written = self.tokenizer.decode(output[0], skip_special_tokens=True)
        tags = [tag.strip() for tag in written.split(self.SEPARATOR.strip())]
        return list(dict.fromkeys(tag for tag in tags if tag))

    # Saves the model to its folder.
    def save(self):
        self.model.save_pretrained(self.model_dir)
        self.tokenizer.save_pretrained(self.model_dir)
        print(f"Saved model to {self.model_dir}")