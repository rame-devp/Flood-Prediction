import { useEffect, useState } from "react";
import api from "../api.js";

/**
 * Everything on the page that moves: the rain now, the alerts and the village forecast.
 * Asks the server every 30 s (every 10 s while a forecast is being made) and loads the forecast
 * again as soon as there is a newer one, so nobody has to reload the page.
 */
export function useLive() {
  const [state, setState] = useState({});

  useEffect(() => {
    let timer;
    let active = true;
    let village;
    async function load() {
      let seconds = 10;
      try {
        const now = await api.live();
        if (!village || (village.forecast?.issued_at ?? null) !== now.forecast_made) village = await api.villageForecast();
        if (!active) return;
        setState({ now, data: { ...village, updating: now.updating, problem: now.problem, today: now.today } });
        if (!now.updating) seconds = 30;
      } catch (error) {
        if (!active) return;
        setState((old) => ({ ...old, error: error.message }));
      }
      timer = setTimeout(load, seconds * 1000);
    }
    load();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, []);

  return state;
}
