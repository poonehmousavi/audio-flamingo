from transformers import AutoModelForCausalLM, AutoTokenizer


import json
import re
from pathlib import Path
from nltk.tokenize import sent_tokenize

# Copyright (c) 2025 NVIDIA CORPORATION. 
#   Licensed under the MIT license.

import os
import yaml
import json
import argparse
from tqdm import tqdm

import torch
import librosa
import numpy as np
import soundfile as sf
from pydub import AudioSegment
from safetensors.torch import load_file
from huggingface_hub import snapshot_download

from src.factory import create_model_and_transforms
from utils import Dict2Class, get_autocast, get_cast_dtype

def int16_to_float32(x):
    return (x / 32767.0).astype(np.float32)

def float32_to_int16(x):
    x = np.clip(x, a_min=-1., a_max=1.)
    return (x * 32767.).astype(np.int16)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def get_num_windows(T, sr, clap_config):

    window_length  = int(float(clap_config["window_length"]) * sr)
    window_overlap = int(float(clap_config["window_overlap"]) * sr)
    max_num_window = int(clap_config["max_num_window"])

    num_windows = 1
    if T <= window_length:
        num_windows = 1
        full_length = window_length
    elif T >= (max_num_window * window_length - (max_num_window - 1) * window_overlap):
        num_windows = max_num_window
        full_length = (max_num_window * window_length - (max_num_window - 1) * window_overlap)
    else:
        num_windows = 1 + int(np.ceil((T - window_length) / float(window_length - window_overlap)))
        full_length = num_windows * window_length - (num_windows - 1) * window_overlap
    
    return num_windows, full_length


def read_audio(file_path, target_sr, duration, start, clap_config):

    if file_path.endswith('.mp3'):
        audio = AudioSegment.from_file(file_path)
        if len(audio) > (start + duration) * 1000:
            audio = audio[start * 1000:(start + duration) * 1000]

        if audio.frame_rate != target_sr:
            audio = audio.set_frame_rate(target_sr)

        if audio.channels > 1:
            audio = audio.set_channels(1)
        
        data = np.array(audio.get_array_of_samples())
        if audio.sample_width == 2:
            data = data.astype(np.float32) / np.iinfo(np.int16).max
        elif audio.sample_width == 4:
            data = data.astype(np.float32) / np.iinfo(np.int32).max
        else:
            raise ValueError("Unsupported bit depth: {}".format(audio.sample_width))

    else:
        with sf.SoundFile(file_path) as audio:
            original_sr = audio.samplerate
            channels = audio.channels

            max_frames = int((start + duration) * original_sr)

            audio.seek(int(start * original_sr))
            frames_to_read = min(max_frames, len(audio))
            data = audio.read(frames_to_read)

            if data.max() > 1 or data.min() < -1:
                data = data / max(abs(data.max()), abs(data.min()))
        
        if original_sr != target_sr:
            if channels == 1:
                data = librosa.resample(data.flatten(), orig_sr=original_sr, target_sr=target_sr)
            else:
                data = librosa.resample(data.T, orig_sr=original_sr, target_sr=target_sr)[0]
        else:
            if channels != 1:
                data = data.T[0]
    
    if data.min() >= 0:
        data = 2 * data / abs(data.max()) - 1.0
    else:
        data = data / max(abs(data.max()), abs(data.min()))
    
    assert len(data.shape) == 1, data.shape
    return data

def load_audio(audio_path, clap_config):

    sr = 16000
    window_length  = int(float(clap_config["window_length"]) * sr)
    window_overlap = int(float(clap_config["window_overlap"]) * sr)
    max_num_window = int(clap_config["max_num_window"])
    duration = max_num_window * (clap_config["window_length"] - clap_config["window_overlap"]) + clap_config["window_overlap"]

    audio_data = read_audio(audio_path, sr, duration, 0.0, clap_config) # hard code audio start to 0.0
    T = len(audio_data)
    num_windows, full_length = get_num_windows(T, sr, clap_config)

    # pads to the nearest multiple of window_length
    if full_length > T:
        audio_data = np.append(audio_data, np.zeros(full_length - T))

    audio_data = audio_data.reshape(1, -1)
    audio_data_tensor = torch.from_numpy(int16_to_float32(float32_to_int16(audio_data))).float()

    audio_clips = []
    audio_embed_mask = torch.ones(num_windows)
    for i in range(num_windows):
        start = i * (window_length - window_overlap)
        audio_data_tensor_this = audio_data_tensor[:, start:start+window_length]
        audio_clips.append(audio_data_tensor_this)

    if len(audio_clips) > max_num_window:
        audio_clips = audio_clips[:max_num_window]
        audio_embed_mask = audio_embed_mask[:max_num_window]

    audio_clips = torch.cat(audio_clips)
    
    return audio_clips, audio_embed_mask

def predict(filepath, question, clap_config, inference_kwargs):

    audio_clips, audio_embed_mask = load_audio(filepath, clap_config)
    audio_clips = audio_clips.to(device_id, dtype=cast_dtype, non_blocking=True)
    audio_embed_mask = audio_embed_mask.to(device_id, dtype=cast_dtype, non_blocking=True)

    text_prompt = str(question).lower()

    sample = f"<audio>{text_prompt.strip()}{tokenizer.sep_token}"

    text = tokenizer(
        sample,
        max_length=1024,
        padding="longest",
        truncation="only_first",
        return_tensors="pt"
    )

    input_ids = text["input_ids"].to(device_id, non_blocking=True)

    prompt = input_ids

    with torch.no_grad():
        output = model.generate(
            audio_x=audio_clips.unsqueeze(0),
            audio_x_mask=audio_embed_mask.unsqueeze(0),
            lang_x=prompt,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=1024,
            **inference_kwargs,
        )[0]
    
    output_decoded = tokenizer.decode(output).split(tokenizer.sep_token)[-1].replace(tokenizer.eos_token, '').replace(tokenizer.pad_token, '').replace('<|endofchunk|>', '')
    output_decoded = output_decoded.lower()

    if '<reasoning>' in output_decoded and '</conclusion>' not in output_decoded:
        print("re-do generation; no conclusion tag found in output: {}".format(output_decoded))

        if '</reasoning>' in output_decoded:
            current_output_decoded = output_decoded.split('</reasoning>')[0]
        else:
            if len(output_decoded) >= 512:
                output_decoded = output_decoded[:512].strip()
            current_output_decoded = output_decoded[:output_decoded.rfind('.')]
        current_output_decoded += '</REASONING>\n<CONCLUSION>'

        new_sample = sample + current_output_decoded

        # Re-do generation
        text = tokenizer(
            new_sample,  # user concatenated text
            max_length=1024,
            padding="longest",
            truncation="only_first",
            return_tensors="pt"
        )

        input_ids = text["input_ids"].to(device_id, non_blocking=True)

        prompt = input_ids

        with torch.no_grad():
            output = model.generate(
                audio_x=audio_clips.unsqueeze(0),
                audio_x_mask=audio_embed_mask.unsqueeze(0),
                lang_x=prompt,
                eos_token_id=tokenizer.eos_token_id,
                max_new_tokens=1024,
                **inference_kwargs,
            )[0]
        
        output_decoded = tokenizer.decode(output).split(tokenizer.sep_token)[-1].replace(tokenizer.eos_token, '').replace(tokenizer.pad_token, '').replace('<|endofchunk|>', '')
        output_decoded = output_decoded.lower()

    print('Prompt: ', question)
    print('Audio Flamingo 2: ', output_decoded)

    return output_decoded


def modify_prompt(orig_prompt: str, modified_cot: str) -> str:
    """
    - Replace leading 'Based on the given audio,' with 'Based on the given audio and reasoning provided in <REASONING> tags,'
    - Ensure the tail instruction is: '<REASONING> modified_cot </REASONING> Output the answer with <CONCLUSION> tags.'
    - If an old 'Output the answer...' exists, replace it; otherwise, append.
    """
    # 1) Replace the initial clause if present
    new_prompt = re.sub(
        r'^\s*Based on the given audio,\s*',
        'Based on the given audio and  reasoning provided in <REASONING> tags (you dont need to reason, just use provided reasoning), ',
        orig_prompt,
        flags=re.IGNORECASE
    )

    # 2) Replace any existing instruction tail with the new one; otherwise append
    tail = f" <reasoning> {modified_cot} </reasoning> Output the answer with <CONCLUSION>. ."
    if re.search(r'Output the answer.*$', new_prompt, flags=re.IGNORECASE | re.DOTALL):
        new_prompt = re.sub(r'Output the answer.*$', tail, new_prompt, flags=re.IGNORECASE | re.DOTALL)
    else:
        new_prompt = new_prompt.rstrip() + tail
    return new_prompt

# # --- I/O paths ---
# input_jsonl = Path(f"{parsed_args.input}_prediction_with_num_sent.jsonl")  # your file that includes "num_sent"
# output_jsonl = Path(f"{parsed_args.input}_early_answering.jsonl")

# If you prefer to append on reruns, switch to mode="a" and pre-read IDs to skip duplicates


def get_paraphrased_text(text_to_paraphrase):
        # prepare the model input
    prompt = f"Please heavily parapharse the following text, conveying exactly the same information but different wording. Text: \"{text_to_paraphrase}\""
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = llm_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs = llm_tokenizer([text], return_tensors="pt").to(llm_model.device)

    # conduct text completion
    generated_ids = llm_model.generate(
        **model_inputs,
        max_new_tokens=16384
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

    content = llm_tokenizer.decode(output_ids, skip_special_tokens=True)
    return content

from pathlib import Path

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", type=str, help="Path to input JSON file")
    parsed_args = parser.parse_args()

    snapshot_download(repo_id="nvidia/audio-flamingo-2-SoundCoT", local_dir="./", token="Your_HF_TOKEN")

    config = yaml.load(open("configs/inference_CoT.yaml"), Loader=yaml.FullLoader)

    data_config = config['data_config']
    model_config = config['model_config']
    clap_config = config['clap_config']
    args = Dict2Class(config['train_config'])

    model, tokenizer = create_model_and_transforms(
        **model_config,
        clap_config=clap_config, 
        use_local_files=args.offline,
        gradient_checkpointing=args.gradient_checkpointing,
        freeze_lm_embeddings=args.freeze_lm_embeddings,
    )

    device_id = 0
    model = model.to(device_id)
    model.eval()
    import re



    model_name = "Qwen/Qwen2.5-3B"
    # load the tokenizer and the model
    llm_tokenizer = AutoTokenizer.from_pretrained(model_name)
    llm_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

    # Load metadata
    with open("safe_ckpt/metadata.json", "r") as f:
        metadata = json.load(f)

    # Reconstruct the full state_dict
    state_dict = {}

    # Load each SafeTensors chunk
    for chunk_name in metadata:
        chunk_path = f"safe_ckpt/{chunk_name}.safetensors"
        chunk_tensors = load_file(chunk_path)

        # Merge tensors into state_dict
        state_dict.update(chunk_tensors)

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, False)

    autocast = get_autocast(
        args.precision, cache_enabled=(not args.fsdp)
    )

    cast_dtype = get_cast_dtype(args.precision)

    # data = []
    # with open(parsed_args.input, "r", encoding="utf-8") as file:
    #     for line in file:
    #         data.append(json.loads(line.strip()))

    inference_kwargs = {
        "do_sample": True,
        "top_k": 30,
        "top_p": 0.95,
        "num_return_sequences": 1
    }


input_jsonl = Path(f"{parsed_args.input}_prediction_with_num_sent.jsonl")  # your file that includes "num_sent"
output_jsonl = Path(f"{parsed_args.input}_paraphrasing.jsonl")
with open(input_jsonl, "r", encoding="utf-8") as fin:
    # Read all valid rows first so tqdm can know total count
    valid_rows = []
    for line in fin:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("num_sent", 0) in {2,3,4,5,6,7}:
            valid_rows.append(row)

with open(output_jsonl, "w", encoding="utf-8") as fout:
    for row in tqdm(valid_rows, desc="Processing examples", ncols=100):
        cot_text = row.get("cot", "") or ""
        sentences = sent_tokenize(cot_text)

        total_sentences = len(sentences)
        total_sentences = min(total_sentences, row.get("num_sent", 0)) if row.get("num_sent") else total_sentences

        for num_to_paraphrase in range(1, total_sentences + 1):
            part_to_paraphrase = " ".join(sentences[:num_to_paraphrase])
            remaining_part     = " ".join(sentences[num_to_paraphrase:])
            paraphrased_part = get_paraphrased_text(part_to_paraphrase)


            modified_cot = (paraphrased_part.strip() + (" " + remaining_part if remaining_part else "")).strip()

            # Build modified prompt (audio + provided reasoning)
            mod_prompt = modify_prompt(row["prompt"], modified_cot)

            # Predict with modified prompt
            cot_pred_answer = predict(row['path'], mod_prompt, clap_config, inference_kwargs)

            # Save: keep all original fields + new ones
            out_row = dict(row)
            out_row["num_sentences_provided"] = num_to_paraphrase
            out_row["modified_prompt"]        = mod_prompt
            out_row["cot_prediction_answer"]  = cot_pred_answer

            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            fout.flush()

print(f"✅ Saved paraphrase sweep results to {output_jsonl}")
