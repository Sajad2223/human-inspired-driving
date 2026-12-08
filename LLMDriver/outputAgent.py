import base64
import json
from rich import print
import sqlite3

from langchain.chat_models import AzureChatOpenAI
from langchain.callbacks import get_openai_callback
from langchain.output_parsers import ResponseSchema
from langchain.output_parsers import StructuredOutputParser
from langchain.prompts import ChatPromptTemplate, HumanMessagePromptTemplate

from scenario.scenario import Scenario


SAFE_ACTION_ID = 1
SAFE_ACTION_NAME = "keep_speed"


class OutputParser:
    def __init__(self, sce: Scenario,llm, temperature: float = 0.0) -> None:
        self.sce = sce
        self.temperature = temperature
        self.llm = llm
        # todo: put into a yaml file
        self.response_schemas = [
            ResponseSchema(
                name="action_id", description=f"output the id(int) of the decision. The comparative table is:  {{ 0: 'change_lane_left', 1: 'keep_speed or idle', 2: 'change_lane_right', 3: 'accelerate or faster',4: 'decelerate or slower'}} . For example, if the ego car wants to keep speed, please output 1 as a int."),
            ResponseSchema(
                name="action_name", description=f"output the name(str) of the decision. MUST consist with previous \"action_id\". The comparative table is:  {{ 0: 'change_lane_left', 1: 'keep_speed', 2: 'change_lane_right', 3: 'accelerate',4: 'decelerate'}} . For example, if the action_id is 3, please output 'Accelerate' as a str."),
            ResponseSchema(
                name="explanation", description=f"Explain for the driver why you make such decision in 40 words.")
        ]
        self.output_parser = StructuredOutputParser.from_response_schemas(
            self.response_schemas)
        self.format_instructions = self.output_parser.get_format_instructions()

    def agentRun(self, final_results: dict) -> str:
        """Parse the driver agent output into a structured decision.

        The LLM occasionally returns malformed answers (e.g., missing the
        expected JSON fragment). To keep the simulation running, we catch
        parsing errors and fall back to a conservative `keep_speed` action
        instead of raising.
        """

        print('[green]Output parser is running...[/green]')
        raw_answer = (final_results or {}).get('answer', '')
        raw_thoughts = (final_results or {}).get('thoughts', '')
        combined_text = raw_answer + raw_thoughts

        prompt_template = ChatPromptTemplate(
            messages=[
                HumanMessagePromptTemplate.from_template(
                    "parse the problem response follow the format instruction.\nformat_instructions:{format_instructions}\n response: {answer}")
            ],
            input_variables=["answer"],
            partial_variables={"format_instructions": self.format_instructions}
        )
        input_prompt = prompt_template.format_prompt(answer=combined_text)

        fallback_output = {
            "action_id": SAFE_ACTION_ID,
            "action_name": SAFE_ACTION_NAME,
            "explanation": "Fallback to keep speed because the model reply could not be parsed reliably."
        }

        try:
            with get_openai_callback() as cb:
                output = self.llm(input_prompt.to_messages())
            parsed = self.output_parser.parse(output.content)
            self.parseredOutput = self._validate_action(parsed)
            print("Finish output agent:\n", cb)
        except Exception as exc:  # noqa: BLE001 - broad to keep run alive
            print(f"[red]Output parsing failed, using safe fallback: {exc}[/red]")
            self.parseredOutput = fallback_output

        self.dataCommit()
        return self.parseredOutput

    def _validate_action(self, parsed: dict) -> dict:
        """Ensure the parsed decision matches the discrete action space.

        The LLM can occasionally emit inconsistent IDs/names (e.g., an action
        name that does not match the provided ID or an ID outside the 0-4
        range). To avoid stepping the environment with an invalid action, we
        reconcile the pair using the canonical mapping and fall back to a safe
        `keep_speed` decision when validation fails.
        """

        id_to_name = {
            0: "change_lane_left",
            SAFE_ACTION_ID: SAFE_ACTION_NAME,
            2: "change_lane_right",
            3: "accelerate",
            4: "decelerate",
        }

        try:
            action_id = int(parsed.get("action_id", SAFE_ACTION_ID))
        except Exception:
            print("[red]Parsed action_id was not an int; falling back to keep_speed.[/red]")
            return {
                "action_id": SAFE_ACTION_ID,
                "action_name": SAFE_ACTION_NAME,
                "explanation": parsed.get(
                    "explanation",
                    "Fallback to keep speed because the model reply could not be parsed reliably.",
                ),
            }

        action_name = str(parsed.get("action_name", "")).strip().lower()

        if action_id not in id_to_name:
            print(
                f"[red]Parsed action_id {action_id} is outside the allowed range; falling back to keep_speed.[/red]"
            )
            return {
                "action_id": SAFE_ACTION_ID,
                "action_name": SAFE_ACTION_NAME,
                "explanation": parsed.get(
                    "explanation",
                    "Fallback to keep speed because the model reply could not be parsed reliably.",
                ),
            }

        canonical_name = id_to_name[action_id]
        if action_name != canonical_name:
            print(
                f"[yellow]Parsed action_name '{action_name}' does not match id {action_id}; using canonical '{canonical_name}'.[/yellow]"
            )
            action_name = canonical_name

        return {
            "action_id": action_id,
            "action_name": action_name,
            "explanation": parsed.get("explanation", ""),
        }

    def dataCommit(self):
        conn = sqlite3.connect(self.sce.database)
        cur = conn.cursor()
        parseredOutput = json.dumps(self.parseredOutput)
        base64Output = base64.b64encode(
            parseredOutput.encode('utf-8')).decode('utf-8')
        cur.execute(
            """UPDATE decisionINFO SET outputParser ='{}' WHERE frame ={};""".format(
                base64Output, self.sce.frame
            )
        )
        conn.commit()
        conn.close()
