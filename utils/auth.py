"""
Authentication & Role-Based Access Control for WMS.
Users stored in data/users.json  |  Passwords hashed with SHA-256.
"""
import streamlit as st
import json
import hashlib
import os
from datetime import datetime

USERS_FILE = "data/users.json"
AUDIT_FILE = "data/audit_log.json"

# ── Role definitions ────────────────────────────────────────────────────────
ROLES = {
    "admin": {
        "label": "👑 Admin",
        "desc": "Quản lý người dùng, toàn quyền xem và thao tác.",
    },
    "analyst": {
        "label": "📊 Data Analyst",
        "desc": "Upload dữ liệu, train model, so sánh và đánh giá model.",
    },
    "manager": {
        "label": "🏭 Warehouse Manager",
        "desc": "Dashboard, dự báo nhu cầu, khuyến nghị tồn kho, mô phỏng.",
    },
    "viewer": {
        "label": "👁️ Viewer",
        "desc": "Xem dashboard và kết quả dự báo cơ bản.",
    },
}


def _hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def _default_users() -> list:
    return [
        {"username": "admin",   "password": _hash("admin123"),   "role": "admin",
         "name": "Administrator",     "email": "admin@wms.local"},
        {"username": "analyst", "password": _hash("analyst123"), "role": "analyst",
         "name": "Data Analyst",      "email": "analyst@wms.local"},
        {"username": "manager", "password": _hash("manager123"), "role": "manager",
         "name": "Warehouse Manager", "email": "manager@wms.local"},
        {"username": "viewer",  "password": _hash("viewer123"),  "role": "viewer",
         "name": "Viewer",            "email": "viewer@wms.local"},
    ]


def _load_users() -> list:
    if not os.path.exists(USERS_FILE):
        _save_users(_default_users())
        return _default_users()
    with open(USERS_FILE) as f:
        return json.load(f)


def _save_users(users: list):
    os.makedirs("data", exist_ok=True)
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


# ── Audit log ───────────────────────────────────────────────────────────────
def audit(action: str, detail: str = ""):
    os.makedirs("data", exist_ok=True)
    try:
        log = json.load(open(AUDIT_FILE)) if os.path.exists(AUDIT_FILE) else []
    except Exception:
        log = []
    user = st.session_state.get("wms_user", {})
    log.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "username":  user.get("username", "anonymous"),
        "role":      user.get("role", "—"),
        "action":    action,
        "detail":    detail,
    })
    with open(AUDIT_FILE, "w") as f:
        json.dump(log[-500:], f, indent=2)


def load_audit_log() -> list:
    if not os.path.exists(AUDIT_FILE):
        return []
    try:
        return json.load(open(AUDIT_FILE))
    except Exception:
        return []


# ── Auth state helpers ───────────────────────────────────────────────────────
def is_authenticated() -> bool:
    return st.session_state.get("wms_authenticated", False)


def current_user() -> dict:
    return st.session_state.get("wms_user", {})


def has_role(*roles: str) -> bool:
    user_role = current_user().get("role", "")
    return user_role in roles or user_role == "admin"


def login(username: str, password: str) -> bool:
    users = _load_users()
    hashed = _hash(password)
    for u in users:
        if u["username"] == username and u["password"] == hashed:
            st.session_state.wms_authenticated = True
            st.session_state.wms_user = {k: v for k, v in u.items() if k != "password"}
            audit("LOGIN", "Đăng nhập thành công")
            return True
    return False


def logout():
    audit("LOGOUT", "Đăng xuất")
    for key in ["wms_authenticated", "wms_user"]:
        st.session_state.pop(key, None)


# ── Login wall ───────────────────────────────────────────────────────────────
def require_login() -> bool:
    if is_authenticated():
        return True
    _render_login_form()
    return False


def require_role(allowed: list) -> bool:
    role = current_user().get("role", "")
    if role == "admin" or role in allowed:
        return True
    _render_access_denied(allowed)
    return False


def _render_login_form():
    st.markdown(
        "<h1 style='text-align:center;margin-top:60px;'>📦 WMS</h1>"
        "<p style='text-align:center;color:gray;'>Warehouse Management System</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    _, col, _ = st.columns([1, 1.8, 1])
    with col:
        with st.container(border=True):
            st.subheader("Đăng nhập")
            username = st.text_input("Tên đăng nhập", placeholder="admin / analyst / manager / viewer")
            password = st.text_input("Mật khẩu", type="password", placeholder="••••••••")
            if st.button("Đăng nhập", type="primary", use_container_width=True):
                if login(username, password):
                    st.rerun()
                else:
                    st.error("Tên đăng nhập hoặc mật khẩu không đúng.")
            st.markdown("---")
            st.caption("**Tài khoản demo:**")
            for u, p, desc in [
                ("admin",   "admin123",   "Admin — toàn quyền"),
                ("analyst", "analyst123", "Data Analyst"),
                ("manager", "manager123", "Warehouse Manager"),
                ("viewer",  "viewer123",  "Viewer"),
            ]:
                st.caption(f"`{u}` / `{p}` — {desc}")


def _render_access_denied(allowed: list):
    st.markdown("---")
    labels = [ROLES.get(r, {}).get("label", r) for r in allowed]
    with st.container(border=True):
        c1, c2 = st.columns([0.08, 0.92])
        with c1:
            st.markdown("## 🔒")
        with c2:
            st.markdown("**Bạn không có quyền truy cập trang này.**")
            st.caption(f"Trang này chỉ dành cho: {', '.join(labels)}")


# ── User management (admin only) ─────────────────────────────────────────────
def list_users() -> list:
    return [{k: v for k, v in u.items() if k != "password"} for u in _load_users()]


def add_user(username: str, password: str, role: str, name: str, email: str) -> str:
    users = _load_users()
    if any(u["username"] == username for u in users):
        return "Tên đăng nhập đã tồn tại."
    users.append({"username": username, "password": _hash(password),
                  "role": role, "name": name, "email": email})
    _save_users(users)
    audit("ADD_USER", f"Thêm user: {username} ({role})")
    return "ok"


def update_user_role(username: str, new_role: str):
    users = _load_users()
    for u in users:
        if u["username"] == username:
            u["role"] = new_role
    _save_users(users)
    audit("UPDATE_ROLE", f"{username} → {new_role}")


def reset_password(username: str, new_password: str):
    users = _load_users()
    for u in users:
        if u["username"] == username:
            u["password"] = _hash(new_password)
    _save_users(users)
    audit("RESET_PASSWORD", f"Reset password: {username}")


def delete_user(username: str) -> str:
    if username == current_user().get("username"):
        return "Không thể xoá tài khoản đang đăng nhập."
    users = [u for u in _load_users() if u["username"] != username]
    _save_users(users)
    audit("DELETE_USER", f"Xoá user: {username}")
    return "ok"
