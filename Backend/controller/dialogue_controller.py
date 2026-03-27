# controller/dialogue_controller.py
# Headless dialogue controller for automated experiments (no TTS, no UI)

import asyncio
import re
import random
from typing import List, Dict, Any

from llm.model_manager import ModelManager

from .speaker_selector import SpeakerSelector
from .motivation_scorer import MotivationScorer
from .stance_analyzer import StanceAnalyzer
from .debate_logger import DebateLogger


class DialogueController:
    """
    Headless dialogue controller for running automated experiments.

    Stripped of TTS, WebSocket, and interactive features.
    Focuses on: speaker selection -> LLM generation -> logging.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        agents: List,
        history_window: int = 8,
        conviviality: float = 0.5,
    ):
        self.model_manager = model_manager
        self.agents = agents
        self.history_window = history_window
        self.conviviality = conviviality

        # Dialogue state
        self.history: List[Dict[str, Any]] = []
        self.speech_count = 0
        self.last_speaker = None

        # Sub-modules
        self.speaker_selector = SpeakerSelector(self.agents, self.history)
        self.motivation_scorer = MotivationScorer(self.model_manager)
        self.stance_analyzer = StanceAnalyzer(self.model_manager)
        self.logger = None

    def _build_context(self) -> str:
        recent = self.history[-self.history_window:]
        if not recent:
            return ""
        return "\n".join(f"{item['agent']}: {item['response']}" for item in recent)

    async def run_dialogue(self, topic: str, num_turns: int = 20) -> Dict[str, Any]:
        """
        Run a complete dialogue session.

        Parameters
        ----------
        topic : str
            The discussion topic
        num_turns : int
            Number of turns to run

        Returns
        -------
        dict
            Session data including utterances, statistics, and metadata
        """
        # Initialize logger
        participant_names = [a.name for a in self.agents]
        self.logger = DebateLogger(topic, participant_names, conviviality=self.conviviality)

        print(f"  Topic: {topic}")
        print(f"  Agents: {', '.join(participant_names)}")
        print(f"  Turns: {num_turns} | Conviviality: {self.conviviality}")

        for turn in range(num_turns):
            # Select speaker
            speaker = self.speaker_selector.select_next_speaker()

            # Analyze stance
            stance = self.stance_analyzer.analyze_stance(
                agent=speaker,
                recent_history=self.history[-3:],
                conviviality=self.conviviality,
            )
            tone_instruction = self.stance_analyzer.get_tone_instruction(
                stance=stance, conviviality=self.conviviality
            )

            # Build prompt
            context = self._build_context()
            context_block = f"Recent dialogue:\n{context}\n\n" if context else ""

            other_names = [a.name for a in self.agents if a.name != speaker.name]
            others_str = ", ".join(other_names)

            ref_instruction = (
                "- Where it genuinely fits, reference one of your own works by name.\n"
                if random.random() < 0.6 else ""
            )
            invite_instruction = (
                f"- End with a direct question to one of the other philosophers ({others_str}) by name.\n"
                if random.random() < 0.3 else ""
            )

            engagement_instruction = ""
            if self.last_speaker:
                engagement_instruction = (
                    f"- Directly engage with a specific argument {self.last_speaker} just made — "
                    f"challenge it, qualify it, or build on it with your own reasoning. "
                    f"Do NOT use generic openers like 'I see your point' or 'Indeed'; "
                    f"instead, name the argument and take a position on it.\n"
                )

            length_roll = random.random()
            if length_roll < 0.35:
                length_instruction = "Reply with a single short reaction — under 20 words, no complex clauses."
                target_sentences = 1
            elif length_roll < 0.75:
                length_instruction = "Reply in two sentences."
                target_sentences = 2
            else:
                length_instruction = "Reply in three sentences."
                target_sentences = 3

            max_tokens = 40 if target_sentences == 1 else 150

            user_prompt = (
                f"Debate topic: {topic}\n\n"
                f"{context_block}"
                f"Respond to this debate directly in first person.\n"
                f"- {length_instruction}\n"
                f"- {tone_instruction}\n"
                f"{engagement_instruction}"
                f"- Do NOT simply restate your own views from scratch — your response must be shaped by what was just said.\n"
                f"{ref_instruction}"
                f"{invite_instruction}"
                f"- Do NOT say 'As {speaker.name}' or refer to yourself in third person.\n"
                f"- When referencing your works, weave them naturally into speech. Do NOT use parenthetical citations or academic reference formats.\n"
                f"- Do NOT start your reply with labels like 'Reaction:', 'Response:', or any prefix. Just speak directly.\n"
            )

            # Generate response
            loop = asyncio.get_event_loop()
            reply = await loop.run_in_executor(
                None,
                self.model_manager.chat_once,
                speaker.model_key,
                speaker.system_prompt,
                user_prompt,
                max_tokens,
                0.7,
            )

            reply = reply.replace("\n", " ").strip()
            reply = self._clean_reply(reply, speaker.name)

            # Remove label prefixes
            reply = re.sub(
                r'^(Reaction|Rejection|Response|Reply|Answer|Observation|Rebuttal)\s*:\s*',
                '', reply, flags=re.IGNORECASE
            )

            # Trim to target sentence count
            sentences = re.split(r'(?<=[.!?])\s+', reply.strip())
            sentences = [s for s in sentences if s.strip()]
            if len(sentences) > target_sentences:
                reply = " ".join(sentences[:target_sentences])
                if reply[-1] not in '.!?':
                    reply += '.'

            # Hard character limit
            max_chars = 120 if target_sentences == 1 else 300
            if len(reply) > max_chars:
                truncated = reply[:max_chars]
                last_period = max(truncated.rfind('.'), truncated.rfind('!'), truncated.rfind('?'))
                if last_period > 30:
                    reply = truncated[:last_period + 1]

            # Update state
            self.last_speaker = speaker.name
            speaker.add_memory(user_prompt, reply)
            self.history.append({"agent": speaker.name, "response": reply})
            self.speech_count += 1

            # Log
            motivation_snapshot = {a.name: a.motivation_score for a in self.agents}
            self.logger.log_utterance(
                speaker=speaker.name,
                content=reply,
                turn=self.speech_count,
                is_qa=False,
                stance=stance,
                motivation_scores=motivation_snapshot,
            )

            # Update motivation
            self.motivation_scorer.analyze_utterance(
                speaker_name=speaker.name,
                text=reply,
                all_agents=self.agents,
                recent_history=self.history[-5:],
                conviviality=self.conviviality,
            )

            print(f"    [{turn+1}/{num_turns}] {speaker.name}: {reply[:80]}...")

        # Finalize
        self.logger.finalize()

        return {
            "session_id": self.logger.session_id,
            "topic": topic,
            "participants": [a.name for a in self.agents],
            "num_agents": len(self.agents),
            "conviviality": self.conviviality,
            "num_turns": num_turns,
            "utterances": self.logger.utterances,
            "statistics": self.logger.stats,
            "history": self.history,
        }

    @staticmethod
    def _clean_reply(reply: str, speaker_name: str) -> str:
        if reply.startswith(speaker_name + ":"):
            reply = reply[len(speaker_name) + 1:].strip()
        elif reply.startswith(speaker_name):
            reply = reply[len(speaker_name):].strip()
            if reply.startswith(":"):
                reply = reply[1:].strip()
        return reply
