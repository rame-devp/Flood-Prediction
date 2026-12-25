import { useEffect, useState } from "react";
import api from "../api.js";

/** The live village forecast: asked for every 15 s while one is being made, otherwise every 5 minutes. */
export function useVillageForecast() {
  const [state, setState] = useState({});

  useEffect(() => {
    let timer;
    let active = true;
    async function load() {
      let seconds = 15;
      try {
        const data = await api.villageForecast();
        if (!active) return;
        setState({ data });
        if (data.forecast && !data.updating) seconds = 300;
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
