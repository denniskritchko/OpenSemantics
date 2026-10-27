"""FastAPI app: POST /analyze {joke} -> tokens, sentiment, network, agent walk."""
from fastapi import FastAPI

app = FastAPI(title="OpenSemantics")
