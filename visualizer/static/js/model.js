const byId = (id) => document.getElementById(id);

async function predict() {
    const result = byId("result");
    const request = {
        topic: byId("topic").value,
        followers: byId("followers").value,
        has_media: byId("media").checked,
    };

    try {
        const response = await fetch("/api/recommend", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(request),
        });
        if (!response.ok) throw new Error("Prediction request failed");

        const data = await response.json();
        result.innerHTML = `
            <b>Recommended day: ${data.recommended_day}</b>
            <h2>${data.probability}% high-reach probability</h2>
            <p class="note">High reach means at least a ${data.threshold}% engagement rate in this dataset. The usual chance is ${data.baseline}%, so use this as a planning estimate—not a guarantee.</p>
            <div class="days">${data.all_days.map((item) => `<div>${item.day.slice(0, 3)}<b>${item.probability}%</b></div>`).join("")}</div>
        `;
    } catch (error) {
        result.textContent = "Please enter valid details and try again.";
    }
    result.style.display = "block";
}

byId("predict-button").addEventListener("click", predict);
