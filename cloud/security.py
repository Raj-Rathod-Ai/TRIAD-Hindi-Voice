import hashlib
import hmac
import secrets

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

def new_token(prefix):
    return prefix+"_"+secrets.token_urlsafe(32)

def password_hash(password):
    salt=secrets.token_bytes(16)
    hashed=hashlib.scrypt(password.encode(),salt=salt,n=16384,r=8,p=1)
    return salt.hex()+":"+hashed.hex()

def verify_password(password,stored):
    try:
        salt,expected=stored.split(":")
        actual=hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=16384,r=8,p=1)
        return hmac.compare_digest(actual,bytes.fromhex(expected))
    except (ValueError,TypeError):
        return False
