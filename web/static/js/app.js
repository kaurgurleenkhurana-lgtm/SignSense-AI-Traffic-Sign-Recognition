
document.addEventListener("DOMContentLoaded", function () {

    document.querySelectorAll("[data-preview-form]").forEach(function(form) {

        form.addEventListener("submit", function(event) {

            event.preventDefault();

            const notice = document.querySelector("[data-notice]");

            if (notice) {
                notice.textContent =
                    "Frontend preview only. Secure Flask authentication will be connected next.";
            }

        });

    });

});
