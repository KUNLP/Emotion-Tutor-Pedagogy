################################################################
# Simple Inference class using OpenAI Batch API
#
# Input:
#   multiple conversation histories
#
# Output:
#   one next assistant turn for each conversation
#
# Local artifacts:
#   batch_jobs/<batch_id>/
#       input.jsonl
#       batch_info.json
#       output.jsonl
#       error.jsonl          (if errors exist)
#       results.json
################################################################

import os
import json
import time
import shutil
import tempfile
from pathlib import Path

from openai import OpenAI

from vllm import SamplingParams, RequestOutput, CompletionOutput

from src.utils.utils import init_logger


logger = init_logger()


class OpenAIInference:
    def __init__(
        self,
        model_name: str,
        batch_jobs_dir: str = "batch_jobs",
    ):
        self.model_name = model_name

        self.api_key = os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. "
                "Please export your OpenAI API key first."
            )

        if "deepseek" in self.model_name.lower():
            raise ValueError(
                "This implementation uses the OpenAI Batch API. "
                "DeepSeek is not supported by this class."
            )

        self.client = OpenAI(api_key=self.api_key)

        # --------------------------------------------------
        # Local root directory for all Batch jobs
        # --------------------------------------------------
        self.batch_jobs_dir = Path(batch_jobs_dir)
        self.batch_jobs_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            "Batch jobs directory: %s",
            self.batch_jobs_dir.resolve(),
        )

    # ======================================================
    # Utils
    # ======================================================

    def _get_max_token_param(
        self,
        max_tokens: int,
    ) -> dict:
        model = self.model_name.lower()

        if (
            model.startswith("gpt-5")
            or model.startswith("o1")
            or model.startswith("o3")
            or model.startswith("o4")
        ):
            return {
                "max_completion_tokens": max_tokens
            }

        return {
            "max_tokens": max_tokens
        }

    def _write_json(
        self,
        path: Path,
        data,
    ):
        with open(
            path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                data,
                f,
                ensure_ascii=False,
                indent=2,
                default=str,
            )

    def _batch_to_dict(
        self,
        batch,
    ):
        """
        Convert OpenAI SDK batch object to JSON-serializable dict.
        """
        if hasattr(batch, "model_dump"):
            return batch.model_dump()

        if hasattr(batch, "to_dict"):
            return batch.to_dict()

        return {
            "id": getattr(batch, "id", None),
            "status": getattr(batch, "status", None),
            "input_file_id": getattr(
                batch,
                "input_file_id",
                None,
            ),
            "output_file_id": getattr(
                batch,
                "output_file_id",
                None,
            ),
            "error_file_id": getattr(
                batch,
                "error_file_id",
                None,
            ),
        }

    # ======================================================
    # Create Batch JSONL
    # ======================================================

    def _create_batch_file(
        self,
        conversations: list,
        sampling_params: SamplingParams,
        file_path: str,
    ):
        """
        Each conversation generates sampling_params.n
        independent Batch requests.
        """

        token_param = self._get_max_token_param(
            sampling_params.max_tokens
        )

        num_requests = 0

        with open(
            file_path,
            "w",
            encoding="utf-8",
        ) as f:

            for conv_idx, conversation in enumerate(
                conversations
            ):

                for generation_idx in range(
                    sampling_params.n
                ):

                    custom_id = (
                        f"conv-{conv_idx}-gen-{generation_idx}"
                    )

                    body = {
                        "model": self.model_name,
                        "messages": conversation,
                        "temperature": sampling_params.temperature,
                        "top_p": sampling_params.top_p,
                        **token_param,
                    }

                    request = {
                        "custom_id": custom_id,
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": body,
                    }

                    f.write(
                        json.dumps(
                            request,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    num_requests += 1

        logger.info(
            "Created Batch input file: %s "
            "(conversations=%d, requests=%d)",
            file_path,
            len(conversations),
            num_requests,
        )

    # ======================================================
    # Upload + Submit
    # ======================================================

    def _submit_batch(
        self,
        file_path: str,
    ):
        with open(
            file_path,
            "rb",
        ) as f:
            uploaded_file = self.client.files.create(
                file=f,
                purpose="batch",
            )

        logger.info(
            "Uploaded Batch input file: %s",
            uploaded_file.id,
        )

        batch = self.client.batches.create(
            input_file_id=uploaded_file.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={
                "model": self.model_name,
            },
        )

        logger.info(
            "Created Batch job: %s",
            batch.id,
        )

        return batch

    # ======================================================
    # Local Batch job directory
    # ======================================================

    def _create_local_batch_job(
        self,
        batch,
        temp_input_path: str,
    ) -> Path:
        """
        Create:

            batch_jobs/<batch_id>/
                input.jsonl
                batch_info.json
        """

        job_dir = (
            self.batch_jobs_dir
            / batch.id
        )

        job_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Preserve exact submitted JSONL locally.
        shutil.copy2(
            temp_input_path,
            job_dir / "input.jsonl",
        )

        self._write_json(
            job_dir / "batch_info.json",
            self._batch_to_dict(batch),
        )

        logger.info(
            "Created local Batch job directory: %s",
            job_dir.resolve(),
        )

        return job_dir

    # ======================================================
    # Wait
    # ======================================================

    def _wait_for_batch(
        self,
        batch_id: str,
        job_dir: Path,
        polling_interval: int = 30,
    ):
        """
        Poll Batch status and continuously overwrite
        batch_info.json with the latest server state.
        """

        terminal_statuses = {
            "completed",
            "failed",
            "expired",
            "cancelled",
        }

        last_status = None

        while True:
            batch = self.client.batches.retrieve(
                batch_id
            )

            # Save current server state locally every poll.
            self._write_json(
                job_dir / "batch_info.json",
                self._batch_to_dict(batch),
            )

            if batch.status != last_status:
                logger.info(
                    "Batch %s status: %s",
                    batch_id,
                    batch.status,
                )
                last_status = batch.status

            if batch.request_counts is not None:
                logger.info(
                    "Batch progress: "
                    "total=%s completed=%s failed=%s",
                    batch.request_counts.total,
                    batch.request_counts.completed,
                    batch.request_counts.failed,
                )

            if batch.status in terminal_statuses:
                return batch

            time.sleep(
                polling_interval
            )

    # ======================================================
    # Download remote result files locally
    # ======================================================

    def _download_batch_artifacts(
        self,
        batch,
        job_dir: Path,
    ):
        """
        Download every available server-side Batch artifact.

        Returns
        -------
        output_text: str | None
        error_text: str | None
        """

        output_text = None
        error_text = None

        # Save final batch metadata again.
        self._write_json(
            job_dir / "batch_info.json",
            self._batch_to_dict(batch),
        )

        # ----------------------------------------------
        # Successful request output
        # ----------------------------------------------
        if batch.output_file_id:
            response = self.client.files.content(
                batch.output_file_id
            )

            output_text = response.text

            with open(
                job_dir / "output.jsonl",
                "w",
                encoding="utf-8",
            ) as f:
                f.write(output_text)

            logger.info(
                "Saved Batch output: %s",
                (job_dir / "output.jsonl").resolve(),
            )

        # ----------------------------------------------
        # Failed request output
        # ----------------------------------------------
        if batch.error_file_id:
            response = self.client.files.content(
                batch.error_file_id
            )

            error_text = response.text

            with open(
                job_dir / "error.jsonl",
                "w",
                encoding="utf-8",
            ) as f:
                f.write(error_text)

            logger.info(
                "Saved Batch error file: %s",
                (job_dir / "error.jsonl").resolve(),
            )

        return output_text, error_text

    # ======================================================
    # Parse Batch output
    # ======================================================

    def _parse_batch_output(
        self,
        output_text: str,
        num_conversations: int,
        sampling_params: SamplingParams,
    ):
        collected_outputs = {
            conv_idx: {}
            for conv_idx in range(
                num_conversations
            )
        }

        for line in output_text.splitlines():

            if not line.strip():
                continue

            result = json.loads(line)

            custom_id = result["custom_id"]

            # conv-123-gen-2
            parts = custom_id.split("-")

            conv_idx = int(parts[1])
            generation_idx = int(parts[3])

            if result.get("error") is not None:
                logger.warning(
                    "Batch request %s failed: %s",
                    custom_id,
                    result["error"],
                )
                continue

            response = result.get("response")

            if response is None:
                logger.warning(
                    "No response for %s",
                    custom_id,
                )
                continue

            status_code = response.get(
                "status_code"
            )

            if status_code != 200:
                logger.warning(
                    "Request %s returned HTTP %s",
                    custom_id,
                    status_code,
                )
                continue

            body = response.get(
                "body",
                {},
            )

            try:
                text = (
                    body["choices"][0]
                    ["message"]["content"]
                )

            except (
                KeyError,
                IndexError,
                TypeError,
            ):
                logger.warning(
                    "Failed to parse response for %s",
                    custom_id,
                )
                continue

            if text is None:
                logger.warning(
                    "Empty message content for %s",
                    custom_id,
                )
                continue

            completion_output = CompletionOutput(
                index=generation_idx,
                text=text,
                token_ids=[],
                cumulative_logprob=0.0,
                logprobs=[],
            )

            collected_outputs[
                conv_idx
            ][
                generation_idx
            ] = completion_output

        request_outputs = []

        for conv_idx in range(
            num_conversations
        ):

            generations = collected_outputs[
                conv_idx
            ]

            if not generations:
                logger.warning(
                    "No successful outputs for conversation %d",
                    conv_idx,
                )
                request_outputs.append(None)
                continue

            completion_outputs = [
                generations[generation_idx]
                for generation_idx
                in sorted(
                    generations.keys()
                )
            ]

            if (
                len(completion_outputs)
                != sampling_params.n
            ):
                logger.warning(
                    "Conversation %d expected %d outputs "
                    "but received %d.",
                    conv_idx,
                    sampling_params.n,
                    len(completion_outputs),
                )

            request_output = RequestOutput(
                request_id=f"conv-{conv_idx}",
                prompt="",
                outputs=completion_outputs,
                prompt_token_ids=[],
                prompt_logprobs=[],
                finished=True,
            )

            request_outputs.append(
                request_output
            )

        return request_outputs

    # ======================================================
    # Save parsed result
    # ======================================================

    def _save_parsed_results(
        self,
        request_outputs: list,
        job_dir: Path,
    ):
        """
        Save a simple JSON representation that is independent
        of vLLM Python objects.
        """

        results = []

        for conv_idx, request_output in enumerate(
            request_outputs
        ):

            if request_output is None:
                results.append(
                    {
                        "conversation_idx": conv_idx,
                        "success": False,
                        "outputs": [],
                    }
                )
                continue

            results.append(
                {
                    "conversation_idx": conv_idx,
                    "success": True,
                    "outputs": [
                        {
                            "index": output.index,
                            "text": output.text,
                        }
                        for output
                        in request_output.outputs
                    ],
                }
            )

        self._write_json(
            job_dir / "results.json",
            results,
        )

        logger.info(
            "Saved parsed results: %s",
            (job_dir / "results.json").resolve(),
        )

    # ======================================================
    # Main interface
    # ======================================================

    def run_batch(
        self,
        conversations: list,
        sampling_params: SamplingParams,
        meta=None,
        polling_interval: int = 30,
        num_batch: int = 4,
    ):
        """
        Generate ONE next assistant turn for each conversation.

        Workflow
        --------
        1. Split conversations into ``num_batch`` chunks.
        2. Create one input JSONL per chunk.
        3. Submit ALL Batch jobs first.
        4. Poll ALL submitted jobs every ``polling_interval`` seconds.
        5. Wait until ALL jobs reach a terminal status.
        6. Download and parse all finished jobs.
        7. Merge outputs back into the original conversation order.

        Example
        -------
        len(conversations) = 100, num_batch = 4

            batch 0: conversations[0:25]
            batch 1: conversations[25:50]
            batch 2: conversations[50:75]
            batch 3: conversations[75:100]

        This creates 4 independent OpenAI Batch jobs and therefore
        4 local directories:

            batch_jobs/<batch_id_0>/
            batch_jobs/<batch_id_1>/
            batch_jobs/<batch_id_2>/
            batch_jobs/<batch_id_3>/

        Each directory contains its own input.jsonl.
        """

        if not conversations:
            return []

        if num_batch < 1:
            raise ValueError("num_batch must be >= 1")

        # Avoid empty shards.
        actual_num_batch = min(
            num_batch,
            len(conversations),
        )

        # --------------------------------------------------
        # Split conversations as evenly as possible
        # --------------------------------------------------
        base_size = (
            len(conversations)
            // actual_num_batch
        )
        remainder = (
            len(conversations)
            % actual_num_batch
        )

        batch_chunks = []
        start_idx = 0

        for batch_idx in range(actual_num_batch):

            chunk_size = (
                base_size
                + (
                    1
                    if batch_idx < remainder
                    else 0
                )
            )

            end_idx = (
                start_idx
                + chunk_size
            )

            batch_chunks.append(
                {
                    "batch_index": batch_idx,
                    "global_start_idx": start_idx,
                    "global_end_idx": end_idx,
                    "conversations": conversations[
                        start_idx:end_idx
                    ],
                }
            )

            start_idx = end_idx

        logger.info(
            "Splitting %d conversations into %d Batch jobs: %s",
            len(conversations),
            actual_num_batch,
            [
                len(item["conversations"])
                for item in batch_chunks
            ],
        )

        # Final result container in original conversation order.
        all_request_outputs = [
            None
            for _ in conversations
        ]

        # Stores every submitted Batch job.
        submitted_jobs = []

        # ==================================================
        # PHASE 1:
        # Create ALL input files and submit ALL jobs first.
        # ==================================================
        try:
            for chunk in batch_chunks:

                batch_idx = chunk["batch_index"]
                batch_conversations = (
                    chunk["conversations"]
                )
                global_start_idx = (
                    chunk["global_start_idx"]
                )
                global_end_idx = (
                    chunk["global_end_idx"]
                )

                logger.info(
                    "Preparing Batch shard %d/%d "
                    "(global range=%d-%d, size=%d)",
                    batch_idx + 1,
                    actual_num_batch,
                    global_start_idx,
                    global_end_idx - 1,
                    len(batch_conversations),
                )

                # ------------------------------------------
                # Temporary JSONL before batch_id is known
                # ------------------------------------------
                with tempfile.NamedTemporaryFile(
                    suffix=".jsonl",
                    delete=False,
                ) as tmp:
                    temp_batch_file_path = tmp.name

                # ------------------------------------------
                # Create shard input JSONL
                # ------------------------------------------
                self._create_batch_file(
                    conversations=batch_conversations,
                    sampling_params=sampling_params,
                    file_path=temp_batch_file_path,
                )

                # ------------------------------------------
                # Submit immediately.
                # IMPORTANT:
                # Do NOT wait here.
                # ------------------------------------------
                batch = self._submit_batch(
                    file_path=temp_batch_file_path,
                )

                # ------------------------------------------
                # Create local batch_jobs/<batch_id>/
                # and preserve its input.jsonl
                # ------------------------------------------
                job_dir = (
                    self._create_local_batch_job(
                        batch=batch,
                        temp_input_path=(
                            temp_batch_file_path
                        ),
                    )
                )

                # Additional local shard metadata.
                self._write_json(
                    job_dir / "shard_info.json",
                    {
                        "batch_index": batch_idx,
                        "num_batch": actual_num_batch,
                        "requested_num_batch": num_batch,
                        "global_start_idx": (
                            global_start_idx
                        ),
                        "global_end_idx": (
                            global_end_idx - 1
                        ),
                        "num_conversations": len(
                            batch_conversations
                        ),
                    },
                )

                submitted_jobs.append(
                    {
                        "batch_index": batch_idx,
                        "batch_id": batch.id,
                        "batch": batch,
                        "job_dir": job_dir,
                        "temp_input_path": (
                            temp_batch_file_path
                        ),
                        "global_start_idx": (
                            global_start_idx
                        ),
                        "global_end_idx": (
                            global_end_idx
                        ),
                        "conversations": (
                            batch_conversations
                        ),
                        "last_status": None,
                    }
                )

            logger.info(
                "Submitted all %d Batch jobs. "
                "Starting joint polling.",
                len(submitted_jobs),
            )

            # ==================================================
            # PHASE 2:
            # Poll ALL jobs together until ALL are terminal.
            # ==================================================
            terminal_statuses = {
                "completed",
                "failed",
                "expired",
                "cancelled",
            }

            while True:

                num_terminal = 0
                num_completed = 0

                for job in submitted_jobs:

                    batch = (
                        self.client.batches.retrieve(
                            job["batch_id"]
                        )
                    )

                    job["batch"] = batch

                    # Keep local metadata up to date.
                    self._write_json(
                        job["job_dir"]
                        / "batch_info.json",
                        self._batch_to_dict(batch),
                    )

                    if (
                        batch.status
                        != job["last_status"]
                    ):
                        logger.info(
                            "Batch shard %d/%d "
                            "(%s) status: %s",
                            job["batch_index"] + 1,
                            actual_num_batch,
                            job["batch_id"],
                            batch.status,
                        )

                        job["last_status"] = (
                            batch.status
                        )

                    if batch.request_counts is not None:
                        logger.info(
                            "Batch shard %d/%d progress: "
                            "total=%s completed=%s failed=%s",
                            job["batch_index"] + 1,
                            actual_num_batch,
                            batch.request_counts.total,
                            batch.request_counts.completed,
                            batch.request_counts.failed,
                        )

                    if (
                        batch.status
                        in terminal_statuses
                    ):
                        num_terminal += 1

                    if batch.status == "completed":
                        num_completed += 1

                logger.info(
                    "Batch group progress: "
                    "%d/%d terminal, %d/%d completed",
                    num_terminal,
                    actual_num_batch,
                    num_completed,
                    actual_num_batch,
                )

                if (
                    num_terminal
                    == actual_num_batch
                ):
                    break

                time.sleep(
                    polling_interval
                )

            logger.info(
                "All %d Batch jobs reached terminal status.",
                actual_num_batch,
            )

            # ==================================================
            # PHASE 3:
            # After ALL jobs are done, download + parse ALL.
            # ==================================================
            for job in submitted_jobs:

                batch = job["batch"]
                job_dir = job["job_dir"]
                batch_idx = job["batch_index"]
                batch_conversations = (
                    job["conversations"]
                )
                global_start_idx = (
                    job["global_start_idx"]
                )

                output_text, error_text = (
                    self._download_batch_artifacts(
                        batch=batch,
                        job_dir=job_dir,
                    )
                )

                # ----------------------------------------------
                # Handle unsuccessful shard
                # ----------------------------------------------
                if batch.status != "completed":

                    logger.error(
                        "Batch shard %d/%d did not "
                        "complete successfully. "
                        "batch_id=%s status=%s",
                        batch_idx + 1,
                        actual_num_batch,
                        batch.id,
                        batch.status,
                    )

                    shard_outputs = [
                        None
                        for _ in batch_conversations
                    ]

                elif output_text is None:

                    logger.error(
                        "Batch shard %d/%d completed "
                        "but has no output file. "
                        "batch_id=%s",
                        batch_idx + 1,
                        actual_num_batch,
                        batch.id,
                    )

                    shard_outputs = [
                        None
                        for _ in batch_conversations
                    ]

                else:

                    # ------------------------------------------
                    # Parse shard-local output
                    # ------------------------------------------
                    shard_outputs = (
                        self._parse_batch_output(
                            output_text=output_text,
                            num_conversations=len(
                                batch_conversations
                            ),
                            sampling_params=(
                                sampling_params
                            ),
                        )
                    )

                    self._save_parsed_results(
                        request_outputs=shard_outputs,
                        job_dir=job_dir,
                    )

                # ----------------------------------------------
                # Merge into original global order
                # ----------------------------------------------
                for (
                    local_idx,
                    request_output,
                ) in enumerate(
                    shard_outputs
                ):

                    global_idx = (
                        global_start_idx
                        + local_idx
                    )

                    if request_output is not None:
                        request_output.request_id = (
                            f"conv-{global_idx}"
                        )

                    all_request_outputs[
                        global_idx
                    ] = request_output

                # ----------------------------------------------
                # Completion marker for each shard
                # ----------------------------------------------
                self._write_json(
                    job_dir / "completed.json",
                    {
                        "batch_id": batch.id,
                        "status": batch.status,
                        "model": self.model_name,
                        "batch_index": batch_idx,
                        "num_batch": actual_num_batch,
                        "requested_num_batch": (
                            num_batch
                        ),
                        "global_start_idx": (
                            job["global_start_idx"]
                        ),
                        "global_end_idx": (
                            job["global_end_idx"]
                            - 1
                        ),
                        "num_conversations": len(
                            batch_conversations
                        ),
                        "num_generations_per_conversation": (
                            sampling_params.n
                        ),
                        "input_file": "input.jsonl",
                        "output_file": (
                            "output.jsonl"
                            if (
                                job_dir
                                / "output.jsonl"
                            ).exists()
                            else None
                        ),
                        "error_file": (
                            "error.jsonl"
                            if (
                                job_dir
                                / "error.jsonl"
                            ).exists()
                            else None
                        ),
                        "results_file": (
                            "results.json"
                            if (
                                job_dir
                                / "results.json"
                            ).exists()
                            else None
                        ),
                        "shard_info_file": (
                            "shard_info.json"
                        ),
                    },
                )

                logger.info(
                    "Batch shard %d/%d fully materialized: %s",
                    batch_idx + 1,
                    actual_num_batch,
                    job_dir.resolve(),
                )

            return all_request_outputs

        finally:
            # Clean only temporary pre-upload JSONL files.
            # batch_jobs/<batch_id>/input.jsonl remains.
            for job in submitted_jobs:
                temp_path = job.get(
                    "temp_input_path"
                )

                if temp_path:
                    try:
                        os.remove(
                            temp_path
                        )
                    except OSError:
                        pass

    def sleep(self):
        pass
