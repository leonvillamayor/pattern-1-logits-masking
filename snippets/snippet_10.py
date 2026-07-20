class BookInfo(BaseModel):
    author: str
    title: str
    year: int

with llm_client(model="gpt-4o-mini", output_schema=BookInfo) as resp:
    info = resp.parse(paragraph)