# Start here: running the site, and the easy questions

One sheet to learn first. Longer answers are in the [viva notes](VIVA_NOTES.md).

## Start the website

1. Open the project folder `Flood-Prediction` and **double-click `start.bat`**.
2. A black window opens. After about 15 seconds the browser opens the site by itself.
3. **Leave the black window open.** It is the program. The browser only shows it.
4. The site first shows the last saved forecast. A new one comes by itself after about a minute.
5. To stop, close the black window.

Say while you do it: *"This one file starts our server. The server opens the website, watches the rain and
runs the AI by itself."*

| If this happens | Do this |
|---|---|
| The browser does not open | Type `http://127.0.0.1:8000` into it |
| "Port in use" in the black window | The site is already running. Open the same address |
| No Wi-Fi, or the hall's Wi-Fi blocks the map or the weather | Use your phone's hotspot. Without internet the site still shows its last forecast |
| Anything else looks stuck | Close the black window and double-click `start.bat` again |

**Practise it three times before the viva**, once with the Wi-Fi off, so that you have seen both.

## The parts, in one line each

| Word | What it means here |
|---|---|
| **Frontend** | What you see in the browser: pages, map, charts. Made with React. Folder `frontend` |
| **Backend, or server** | The program in the black window. It gets the data, runs the AI and answers the website. Python with FastAPI. Folder `backend` |
| **API** | The way two programs talk. Our website asks our server for the forecast. Our server asks Open-Meteo for the weather |
| **Model** | The trained AI, saved as files in `experiments/real_hybrid`. It learned once; now it only answers |
| **Training** | Letting the AI study past floods until it finds the pattern. Took hours, done before the viva |
| **Dataset** | The past floods, rain, rivers and land it learned from. Folder `data` |
| **127.0.0.1** | "This laptop". The site runs here, not on the internet |
| **GitHub** | Where our code and its history are kept, so the whole team can work on it |

How they connect:

```
satellites and weather  →  server (Python)  →  AI model  →  saved forecast  →  website
```

## Easy questions, short answers

**What does your project do?**
It names the villages in Ampara, Batticaloa and Trincomalee where flooding is expected, today and in the
next three days.

**How do you start it?**
I double-click `start.bat`. It starts the server, and the server does the rest.

**Which languages and tools did you use?**
Python for the data, the AI and the server. JavaScript with React for the website. LightGBM and TensorFlow
for the AI. FastAPI for the server and Leaflet for the map.

**Where does the data come from?**
Floods: Copernicus radar satellites. Rain: NOAA weather satellites and Open-Meteo. River flow: GloFAS. All free, all real.

**Where is it stored? Do you have a database?**
In files inside the project: CSV tables, and JSON for the forecast. We have about 400,000 examples, one user
and no accounts, so files are enough. A public version would get a database.

**Is it live?**
Yes. A new rain picture every 10 minutes. A new forecast every 3 hours, and at once when rain starts.

**What is the hybrid model?**
Two kinds of AI answer the same question, and we take the average. LightGBM is machine learning and weighs all
the facts. The Bi-LSTM network is deep learning and reads the 30 days of rain in order.

**What goes in, and what comes out?**
In: 30 days of rain and river flow, past floods, and facts about the land. Out: for each village and day, the
chance of flooding and the level.

**What is the difference between red and yellow?**
Red is "flooding expected": a chance of 50% or more. Yellow is "on alert": 25 to 50%.

**How do you know it works?**
We tested it on years it had never seen. On 47 dates it expected flooding in 3 or more villages, three days ahead.
On all 47 that happened.

**Is it always right?**
No. Three days ahead it misses about half of the village floods, and about half of its warnings are false
alarms. We show that on the site.

**Has it been right in real life?**
We have one live check so far. On 29 December the satellite saw 9 flooded villages. Our forecast of two days
before had warned 8 of them. It had also warned 15 villages that stayed dry.

**Does it need internet?**
For new rain and new forecasts, yes. The AI itself runs on this laptop.

**What happens if you close the black window?**
The server stops, so the site stops too. I double-click `start.bat` again.

**Why is it not on the internet?**
It needs a computer that is always on. It runs on any laptop with our folder; for the public it would move to
a server, after the Disaster Management Centre agrees.

**Did you use AI to build it?**
Yes. An AI coding assistant wrote much of the code. We chose the problem, the area and the data, insisted on
real data, and checked the results. Then show that you understand it: start the site and explain one village.

## If you do not know the answer

Say *"I don't know that detail, but I can show you where it is"*, and open **How it works** on the site. Do not
guess a number: every number is on that page.
