"""Insight Q&A Agent — answers business questions with RAG context."""
import os
import pandas as pd
import anthropic


class InsightQAAgent:
    name = "Insight Q&A"

    def answer(
        self,
        question: str,
        df: pd.DataFrame,
        semantic_model: dict,
        chat_history: list,
        rag_context: str = "",          # ← injected by orchestrator
    ) -> dict:
        logs = [f"Processing question: {question[:80]}"]

        schema       = self._describe_schema(df, semantic_model)
        sample       = df.head(3).to_string(index=False)
        pandas_result = self._try_pandas(question, df, semantic_model)
        logs.append(f"Pandas result: {str(pandas_result)[:100]}")

        history_str = "\n".join(
            [f"User: {h['q']}\nAssistant: {h['a']}" for h in chat_history[-6:]]
        )

        rag_section = (
            f"\n\nRelevant retrieved context (use this to answer follow-up questions):\n{rag_context}"
            if rag_context.strip() else ""
        )

        prompt = f"""You are a precise business data analyst. You have access to a dataset with this schema:

{schema}

Sample rows:
{sample}{rag_section}

Recent conversation:
{history_str}

Data query result for the current question: {pandas_result}

User question: {question}

Rules:
1. Only answer based on the data provided. NEVER invent numbers.
2. If data is missing, say: "I do not have [X] in this dataset."
3. Use the retrieved context above to answer follow-up questions about anomalies or previous findings.
4. When the user says "that anomaly", "that drop", "those results" — refer to the retrieved context and conversation history.
5. Keep answers concise and business-focused (2-4 sentences max).
6. Format numbers clearly (e.g., 1,234.56, 15.3%).

Answer:"""

        answer = self._call_claude(prompt)
        logs.append("Answer generated")
        return {"answer": answer, "logs": logs}

    def _call_claude(self, prompt: str) -> str:
        try:
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY not set")
            client = anthropic.Anthropic(api_key=api_key)
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            for block in response.content:
                if hasattr(block, "text") and block.text:
                    return block.text.strip()
            return "The model returned an empty response. Please rephrase."
        except anthropic.APIConnectionError:
            return "Unable to reach the analysis engine. Please check your connection."
        except anthropic.AuthenticationError:
            return "API authentication failed. Please verify the ANTHROPIC_API_KEY."
        except anthropic.RateLimitError:
            return "Rate limit reached. Please wait a moment and try again."
        except Exception as e:
            return f"Could not process question. {type(e).__name__}: {str(e)}"

    def _describe_schema(self, df: pd.DataFrame, semantic_model: dict) -> str:
        tc = semantic_model.get("time_column")
        return "\n".join([
            f"Rows: {len(df)}",
            f"Metrics (numeric): {', '.join(semantic_model.get('metrics', []))}",
            f"Dimensions (categorical): {', '.join(semantic_model.get('dimensions', []))}",
            f"Time column: {tc or 'none'}",
            f"Date range: {df[tc].min()} to {df[tc].max()}" if tc else "Date range: N/A",
        ])

    def _try_pandas(self, question: str, df: pd.DataFrame, semantic_model: dict) -> str:
        q       = question.lower()
        metrics = semantic_model.get("metrics", [])
        dims    = semantic_model.get("dimensions", [])
        try:
            if any(w in q for w in ["total", "sum"]):
                for m in metrics:
                    if m.lower() in q:
                        return f"Total {m} = {df[m].sum():,.2f}"
            if any(w in q for w in ["average", "avg", "mean"]):
                for m in metrics:
                    if m.lower() in q:
                        return f"Average {m} = {df[m].mean():,.2f}"
            if any(w in q for w in ["highest", "maximum", "max"]):
                for d in dims:
                    if d.lower() in q:
                        for m in metrics:
                            if m.lower() in q:
                                row = df.loc[df[m].idxmax()]
                                return f"Highest {m}: {row[d]} = {row[m]:,.2f}"
            if "anomal" in q:
                return "See anomaly detection results for detailed breakdown."
            return "No direct pandas computation — using full context."
        except Exception as e:
            return f"Pandas error: {str(e)}"
