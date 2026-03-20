import streamlit as st
from utils.auth import require_login, require_role, list_users, add_user, update_user_role, reset_password, delete_user, ROLES, audit

st.set_page_config(page_title="User Management - WMS", page_icon="👥", layout="wide")

if not require_login(): st.stop()
if not require_role(["admin"]): st.stop()

st.title("👥 Quản lý người dùng")
st.markdown("Thêm, sửa quyền, reset mật khẩu hoặc xoá tài khoản người dùng trong hệ thống.")

users = list_users()

# ── User table ────────────────────────────────────────────────────────────────
st.header("📋 Danh sách người dùng")

import pandas as pd
df = pd.DataFrame(users)
if not df.empty:
    df["role_label"] = df["role"].map({k: v["label"] for k, v in ROLES.items()})
    st.dataframe(
        df[["username", "name", "email", "role_label"]].rename(columns={
            "username": "Tên đăng nhập", "name": "Họ tên",
            "email": "Email", "role_label": "Vai trò"
        }),
        use_container_width=True, hide_index=True
    )

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(["➕ Thêm user", "✏️ Đổi quyền", "🔑 Reset mật khẩu", "🗑️ Xoá user"])

with tab1:
    st.subheader("Thêm tài khoản mới")
    with st.form("add_user_form"):
        c1, c2 = st.columns(2)
        new_user  = c1.text_input("Tên đăng nhập *")
        new_name  = c2.text_input("Họ tên *")
        new_email = c1.text_input("Email")
        new_pw    = c2.text_input("Mật khẩu *", type="password")
        new_role  = st.selectbox("Vai trò", list(ROLES.keys()),
                                  format_func=lambda r: ROLES[r]["label"])
        if st.form_submit_button("Thêm người dùng", type="primary"):
            if not new_user or not new_name or not new_pw:
                st.error("Vui lòng điền đầy đủ các trường bắt buộc.")
            else:
                result = add_user(new_user, new_pw, new_role, new_name, new_email)
                if result == "ok":
                    st.success(f"✅ Đã thêm tài khoản **{new_user}** ({ROLES[new_role]['label']})")
                    st.rerun()
                else:
                    st.error(result)

with tab2:
    st.subheader("Thay đổi vai trò")
    usernames = [u["username"] for u in users]
    sel_user = st.selectbox("Chọn người dùng", usernames, key="role_sel")
    current_role = next((u["role"] for u in users if u["username"] == sel_user), "viewer")
    new_role_val = st.selectbox("Vai trò mới", list(ROLES.keys()),
                                index=list(ROLES.keys()).index(current_role),
                                format_func=lambda r: ROLES[r]["label"], key="new_role_val")
    if st.button("Cập nhật vai trò", type="primary", key="btn_role"):
        update_user_role(sel_user, new_role_val)
        st.success(f"✅ Đã đổi vai trò của **{sel_user}** → {ROLES[new_role_val]['label']}")
        st.rerun()

with tab3:
    st.subheader("Reset mật khẩu")
    sel_user_pw = st.selectbox("Chọn người dùng", usernames, key="pw_sel")
    new_pw_val  = st.text_input("Mật khẩu mới", type="password", key="new_pw_val")
    if st.button("Reset mật khẩu", type="primary", key="btn_pw"):
        if not new_pw_val:
            st.error("Nhập mật khẩu mới.")
        else:
            reset_password(sel_user_pw, new_pw_val)
            st.success(f"✅ Đã reset mật khẩu cho **{sel_user_pw}**")

with tab4:
    st.subheader("Xoá tài khoản")
    sel_del = st.selectbox("Chọn người dùng cần xoá", usernames, key="del_sel")
    st.warning(f"⚠️ Hành động này không thể hoàn tác. Bạn sắp xoá tài khoản **{sel_del}**.")
    if st.button("Xoá người dùng", type="primary", key="btn_del"):
        result = delete_user(sel_del)
        if result == "ok":
            st.success(f"✅ Đã xoá tài khoản **{sel_del}**")
            st.rerun()
        else:
            st.error(result)
