// Example tools for: node makima.mjs --tools ./my-tools.example.mjs "orbital period at 420 km?"
// Each tool has a name, a one-line description, its parameters (type: float, int, str or bool) and run(args).
// Whatever run() returns is shown to Makima as the tool result, so return small plain objects.
export const tools = [
  {
    name: 'orbit_period',
    description: 'Orbital period of a circular orbit around Earth at a given altitude',
    parameters: { altitude_km: { description: 'Height above the surface in km', type: 'float' } },
    run: ({ altitude_km }) => {
      const r = (6371 + Number(altitude_km)) * 1000;
      return { minutes: Math.round((2 * Math.PI * Math.sqrt(r ** 3 / 3.986004e14)) / 6) / 10 };
    },
  },
];
