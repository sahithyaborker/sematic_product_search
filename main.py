from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session

from .database import SessionLocal, engine
from .models import Product
from .schemas import ProductCreate
from .vector_store import add_embedding, search_embedding
from .products import sample_products

from .database import Base

app = FastAPI(title="Semantic Product Search")

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.on_event("startup")
def load_products():
    db = SessionLocal()
    if db.query(Product).count() == 0:
        for p in sample_products:
            product = Product(**p)
            db.add(product)
            db.commit()
            db.refresh(product)
            add_embedding(product.description, product.id)
    db.close()

@app.post("/product")
def add_product(product: ProductCreate, db: Session = Depends(get_db)):
    db_product = Product(**product.dict())
    db.add(db_product)
    db.commit()
    db.refresh(db_product)
    add_embedding(db_product.description, db_product.id)
    return {"message": "Product added successfully"}

@app.get("/search")
def search(query: str, db: Session = Depends(get_db)):
    product_ids = search_embedding(query)
    products = db.query(Product).filter(Product.id.in_(product_ids)).all()
    return products

@app.get("/health")
def health():
    return {"status": "ok"}
