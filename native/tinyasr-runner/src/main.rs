// SPDX-License-Identifier: GPL-3.0-or-later

use std::env;
use std::error::Error;
use std::io::{self, BufReader, Read, Write};

use tinyasr::{DEFAULT_BEAM, Models, Transcription, Word};

fn append_words(text: &mut String, words: Vec<Word>) {
    for word in words {
        if !text.is_empty() && !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
}

fn recognize(
    input: &mut impl Read,
    mut samples: usize,
    mut transcription: Transcription<'_>,
) -> io::Result<String> {
    let mut pcm = [0.0; 4096];
    let mut bytes = [0; 4096 * 4];
    let mut text = String::new();
    while samples != 0 {
        let count = samples.min(pcm.len());
        input.read_exact(&mut bytes[..count * 4])?;
        for (sample, value) in pcm.iter_mut().zip(bytes[..count * 4].chunks_exact(4)) {
            *sample = f32::from_le_bytes(value.try_into().unwrap());
        }
        transcription.push(&pcm[..count]);
        for words in transcription.by_ref() {
            append_words(&mut text, words);
        }
        samples -= count;
    }
    transcription.finish();
    for words in transcription {
        append_words(&mut text, words);
    }
    Ok(text)
}

fn serve(models: &Models, input: impl Read, mut output: impl Write) -> Result<(), Box<dyn Error>> {
    let mut input = BufReader::new(input);
    writeln!(output, "READY 1")?;
    output.flush()?;
    loop {
        // Requests carry a two-byte language, u32 sample count, and mono f32 PCM, all little-endian.
        let mut header = [0; 6];
        if input.read(&mut header[..1])? == 0 {
            return Ok(());
        }
        input.read_exact(&mut header[1..])?;
        let language = std::str::from_utf8(&header[..2])?;
        let samples = u32::from_le_bytes(header[2..].try_into().unwrap()) as usize;
        let transcription = Transcription::new(models, language, DEFAULT_BEAM)?;
        let text = recognize(&mut input, samples, transcription)?;
        writeln!(output, "OK {}", text.replace(['\r', '\n'], " "))?;
        output.flush()?;
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let asr = args.next().ok_or("expected TinyASR model path")?;
    let vad = args.next().ok_or("expected Silero VAD model path")?;
    if args.next().is_some() {
        return Err("expected two model paths".into());
    }
    let mut models = Models::load_file(asr, vad)?;
    for language in ["en", "ru", "uk"] {
        Transcription::new(&models, language, DEFAULT_BEAM)?;
    }
    models.set_threads(4);
    serve(&models, io::stdin().lock(), io::stdout().lock())
}

fn main() {
    if let Err(error) = run() {
        // Write failures to the response channel so the app surfaces them during warmup or decode.
        let _ = writeln!(
            io::stdout(),
            "ERROR {}",
            error.to_string().replace(['\r', '\n'], " ")
        );
        std::process::exit(1);
    }
}
