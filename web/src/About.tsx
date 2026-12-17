export default function About() {
  return (
    <main className="page">
      <h1>About Brainiac</h1>
      <p>Brainiac is a free website for learning about brain disorders by changing a simulated brain and seeing what the simulation does. It is made for students aged 13 and over and for anyone curious. You do not need an account.</p>
      <h2>How it works</h2>
      <ul>
        <li>The brain is a computer model of 80 areas of the cortex, run with the open-source neurolib library.</li>
        <li>Each severity setting was simulated ahead of time. The page shows those saved results.</li>
        <li>The descriptions of what each area does cite their sources. The model itself only simulates activity. It does not simulate what an area does.</li>
      </ul>
      <h2>Disclaimer</h2>
      <p><strong>This is a simulation, not a person.</strong> It does not diagnose, predict what will happen to anyone, or give medical advice or treatment advice. It leaves out most of what happens in a real brain and a real illness. If you are worried about your health or someone else's, talk to a doctor.</p>
      <h2>More</h2>
      <p>The papers, the simplifications and the limits are on the <a href="#/citations">Citations page</a>. <a href="#/">Back to the simulator</a>.</p>
    </main>
  );
}
