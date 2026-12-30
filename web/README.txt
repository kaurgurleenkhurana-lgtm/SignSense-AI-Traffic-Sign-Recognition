SignSense AI colourful gradient frontend starter

Folders:
- templates: login, signup, forgot password, reset password and dashboard pages
- static/css/style.css: shared responsive styling
- static/js/app.js: small frontend preview interactions

IMPORTANT: Forms are frontend-only previews. They do not create accounts, authenticate users, send reset emails, or change passwords. We will implement those securely with Flask, SQLite, password hashing and a reset-token/email flow.

Flask note: the HTML files use relative asset paths for a static preview. When integrating with Flask, change the stylesheet/script links to url_for('static', filename='css/style.css') and url_for('static', filename='js/app.js'), and place templates/ and static/ beside app.py.
