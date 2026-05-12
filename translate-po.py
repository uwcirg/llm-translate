#!/usr/bin/env python3

import argparse
import json
import logging
import sys
import time

import polib
import requests


DEFAULT_MODEL = "default"


def build_messages(
    system_prompt: str,
    locale: str,
    entry: polib.POEntry,
):
    """
    Build OpenAI-compatible Responses API input.
    """

    entry_payload = {
        "msgctxt": entry.msgctxt,
        "msgid": entry.msgid,
        "msgstr": entry.msgstr,
        "comment": entry.comment,
        "tcomment": entry.tcomment,
        "occurrences": entry.occurrences,
        "flags": list(entry.flags),
    }

    user_prompt = (
        f"Translate the following PO entry into locale '{locale}'.\n"
        "Preserve placeholders, formatting, markup, escape sequences, "
        "and printf-style substitutions exactly.\n\n"
        "Return ONLY valid JSON with this schema:\n\n"
        "{\n"
        '  "msgstr": "translated string"\n'
        "}\n\n"
        "PO entry:\n"
        f"{json.dumps(entry_payload, ensure_ascii=False, indent=2)}"
    )

    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]


def call_vllm_api(base_url, api_key, model, messages, timeout=120):
    """
    Call a vLLM server exposing the OpenAI-compatible Responses API.
    """

    url = base_url.rstrip("/") + "/v1/responses"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "input": messages,
        "temperature": 0.2,
        "text": {
            "format": {
                "type": "json_object"
            }
        },
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=timeout,
    )

    response.raise_for_status()

    data = response.json()

    content = data["output"][0]["content"][0]["text"]

    return json.loads(content)


def apply_translation(entry, translation_json):
    """
    Apply translation results to the PO entry.
    """

    entry.msgstr = translation_json.get("msgstr", "").strip()

    if "fuzzy" not in entry.flags:
        entry.flags.append("fuzzy")


def is_untranslated(entry):
    """
    Determine whether an entry is untranslated.
    """

    if entry.obsolete:
        return False

    return not entry.msgstr.strip()


def collect_stats(po):
    total = 0
    translated = 0
    untranslated = 0
    fuzzy = 0
    obsolete = 0

    for entry in po:
        total += 1

        if entry.obsolete:
            obsolete += 1
            continue

        if "fuzzy" in entry.flags:
            fuzzy += 1

        if is_untranslated(entry):
            untranslated += 1
        else:
            translated += 1

    return {
        "total": total,
        "translated": translated,
        "untranslated": untranslated,
        "fuzzy": fuzzy,
        "obsolete": obsolete,
    }


def print_stats(stats):
    print("")
    print("PO File Statistics")
    print("------------------")
    print(f"Total entries : {stats['total']}")
    print(f"Translated    : {stats['translated']}")
    print(f"Untranslated  : {stats['untranslated']}")
    print(f"Fuzzy         : {stats['fuzzy']}")
    print(f"Obsolete      : {stats['obsolete']}")
    print("")


def process_po_file(
    input_path,
    output_path,
    base_url,
    api_key,
    model,
    system_prompt,
    locale,
    delay=0.0,
    verbose=False,
):
    po = polib.pofile(input_path)

    stats = collect_stats(po)

    if verbose:
        print_stats(stats)

    untranslated_entries = [
        entry for entry in po if is_untranslated(entry)
    ]

    total_to_translate = len(untranslated_entries)

    if total_to_translate == 0:
        logging.info("No untranslated entries found.")
        po.save(output_path)
        return

    translated_count = 0
    failed_count = 0

    for index, entry in enumerate(untranslated_entries, start=1):
        progress = f"[{index}/{total_to_translate}]"

        logging.info(
            "%s Translating: %s",
            progress,
            entry.msgid.replace("\n", "\\n")[:80],
        )

        try:
            messages = build_messages(
                system_prompt=system_prompt,
                locale=locale,
                entry=entry,
            )

            translation_json = call_vllm_api(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
            )

            apply_translation(entry, translation_json)

            translated_count += 1

            logging.info(
                "%s Translation complete",
                progress,
            )

            if delay > 0:
                time.sleep(delay)

        except Exception as exc:
            failed_count += 1

            logging.exception(
                "%s Failed to translate entry '%s': %s",
                progress,
                entry.msgid,
                exc,
            )

    po.save(output_path)

    logging.info("")
    logging.info("Translation finished")
    logging.info("--------------------")
    logging.info("Translated : %d", translated_count)
    logging.info("Failed     : %d", failed_count)
    logging.info("Output     : %s", output_path)

    if verbose:
        final_stats = collect_stats(po)
        print_stats(final_stats)


def main():
    parser = argparse.ArgumentParser(
        description="Translate untranslated PO entries using a vLLM OpenAI-compatible Responses API."
    )

    parser.add_argument(
        "--base-url",
        required=True,
        help="Base URL for the vLLM server, e.g. http://localhost:8000",
    )

    parser.add_argument(
        "--api-key",
        required=True,
        help="API key for the vLLM endpoint",
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input PO/POT file",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output translated PO file",
    )

    parser.add_argument(
        "--locale",
        required=True,
        help="Target translation locale/language, e.g. fr_FR, de_DE, ja_JP",
    )

    parser.add_argument(
        "--system-prompt",
        required=True,
        help="System prompt text",
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name exposed by vLLM",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional delay between requests in seconds",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show PO stats and per-entry progress",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    try:
        process_po_file(
            input_path=args.input,
            output_path=args.output,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            system_prompt=args.system_prompt,
            locale=args.locale,
            delay=args.delay,
            verbose=args.verbose,
        )

    except KeyboardInterrupt:
        logging.warning("Interrupted by user")
        sys.exit(1)


if __name__ == "__main__":
    main()
